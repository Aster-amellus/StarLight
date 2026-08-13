# Analysis-First Optimizer Refactor Plan

## Goal

Refactor MIR O1 legality so that optimizations consume reusable, program-point
analysis proofs instead of pass-local syntax scans. Every migrated rewrite must
be justified by an explicit invariant, and every unknown fact must reject.

The project is complete only when all of the following hold:

1. each new or extended analysis turns at least one previously unknown safe
   case into a proved fact;
2. at least two production consumers use that fact;
3. the equivalent pass-local proof code is deleted;
4. positive, negative, and boundary tests exercise the analysis result rather
   than a benchmark-specific shape;
5. every behavior unlock survives lowering and reduces a named cost in the
   final RV64GC hot region without an offsetting spill/frame, memory, branch,
   dependency-chain, or uncontrolled code-footprint regression.

Compile time is outside the acceptance gate. Runtime measurements are optional
diagnostics only and do not gate completion. Profitability is decided from
final RV64GC assembly; legality is decided only from compiler analyses.

## Non-goals

- No benchmark, source, function, or helper-name matching.
- No pass-local pattern recognizer presented as an analysis.
- No optimistic result for incomplete, over-budget, may-alias, may-wrap, or
  conflicting data-flow states.
- No parallel global cost model inside the compiler.
- No duplicate `AffineMemoryAccess`, MemorySSA, range, or alias substrate when
  an existing analysis can be extended.
- No broad transform rewrite before its missing proof and responsible final
  assembly cost have been localized.

## Proof contract

Every analysis query returns a proof-bearing fact or an explicit conservative
state. Consumers may rewrite only on the proof-bearing result.

```text
analysis input + dependencies
    -> proved fact | Uninitialized | Conflict | Unknown(reason)
    -> at least two consumers
    -> legality decision
    -> rewrite and cleanup
    -> final RV64GC cost comparison
```

An analysis phase is not complete when it merely centralizes rejection checks.
Its positive tests must demonstrate a safe case that the previous local scan
could not prove, such as a program point with one reaching definition despite
multiple syntactic definitions elsewhere in the function.

## Validation contract

Correctness and profitability are separate gates.

### Correctness gate

- exact analysis tests at the owning layer;
- exact positive and negative consumer tests;
- MIR/SSA verification on frozen samples;
- focused test binaries, followed by `cargo fmt --check` and `cargo test` at the
  integration boundary;
- functional suites before the final behavior-changing integration commit.

### Assembly-profitability gate

For each behavior unlock, freeze one positive, one legality-negative, and one
pressure/edge sample before editing behavior. Compare the same compiler flags
and the same final RV64GC functions before and after.

Record, by hot region rather than total file count:

- address materialization and serial address-chain operations;
- loads, stores, calls, and branches;
- multiply, divide, remainder, and shifts when relevant;
- frame references and spill/reload evidence;
- added setup work, dependency height, and static code footprint.

Keep a change only when the intended hot cost falls and no offsetting category
plausibly erases it. Abort that behavior unlock when final assembly is
unchanged, the proof remains unknown, or the assembly trade is negative. An
analysis-only refactor may remain only when it has two migrated consumers,
deletes duplicated proof code, and is behavior preserving. Runtime regressions
and compile-time regressions are not completion gates for this plan.

## Worktree and artifact rules

- Preserve unrelated dirty files and stage explicit paths only.
- Store generated evidence under `temp_result/analysis-first/<phase>/`.
- Record the exact source revision, compiler binary, flags, commands, and
  assembly paths with every comparison.
- Keep analysis, behavior migration, and behavior unlock in reviewable commits.

## Phase 1: program-point reaching definitions

### Missing invariant

Address strength reduction and SSA scalar promotion currently maintain separate
definition-site scans. They can reject a local because it has multiple
syntactic definitions even when the queried program point has exactly one
reaching definition. They also duplicate use-before-definition and dominance
reasoning.

### Analysis API

Add `src/mir/analysis/reaching_definition.rs` and cache it through
`MirAnalysisManager`.

```rust
pub struct ProgramPoint {
    pub block: BasicBlockId,
    pub statement_boundary: usize,
}

pub struct DefSite {
    pub local: LocalId,
    pub location: DefLocation,
}

pub enum DefLocation {
    Statement { block: BasicBlockId, statement: usize },
    Call { block: BasicBlockId },
}

pub enum ReachingOrigin {
    EntryParam(LocalId),
    InitialZero(LocalId),
    Unique(DefSite),
    Conflict,
    Unknown(ReachingUnknown),
}
```

Required queries:

- `origin_at(local, point)`;
- `definition_rvalue(def_site)`;
- `definition_reaches(def_site, point)`;
- `value_use_points(local)`;
- `all_value_uses_reached_by(def_site)`;
- `definition_before_in_region_invocation(entry, blocks, local, point)` returning
  `NoDefinition | MayDefinition | Unknown(reason)`.

The forward data-flow join preserves a definition only when all reachable
incoming states agree. Entry parameters begin as `EntryParam`; other scalar
locals begin as `InitialZero`, matching the SSA builder's SysY zero-value
convention. Direct assignments, zero initialization, and call destinations
create definitions. Indirect writes or calls that may modify address-exposed
locals conservatively invalidate those locals. Solver incompleteness or budget
exhaustion returns `Unknown`.

This phase proves only the static origin reaching one program point. It must
not expose a `same_value` query based solely on equal static definition sites:
inside a loop, one statement can execute multiple times and produce different
dynamic values. Cross-point value equality belongs to Phase 2 and additionally
requires proof that every path between the points avoids direct definitions,
indirect clobbers, and re-execution through a backedge.

The region query answers a different question needed by loop transforms. It
starts a fresh invocation at the region entry and excludes edges that re-enter
that entry. It can therefore prove that no induction definition executes
earlier in the current iteration even when the ordinary reaching origin at the
loop header is `Conflict` between the entry seed and a prior-iteration latch
definition. Any direct definition, possible indirect clobber, call effect,
unreachable point, or incomplete solve yields `MayDefinition` or `Unknown`;
consumers must reject both.

Initial manager dependencies are CFG and alias facts. Any mutation of CFG,
scalar values, address values, memory effects, locals, or the function list
invalidates the cached result until a narrower preservation proof is added.

### Required analysis tests

Add tests to `tests/mir_analysis.rs` for:

1. a point with a unique reaching definition even though the function contains
   another definition on a path that cannot reach that point;
2. conflicting definitions at a merge;
3. the `InitialZero` source before the first local definition;
4. entry-parameter provenance;
5. an address-exposed local invalidated by a possible indirect write or unknown
   call.

The first test must be RED before the analysis exists and must demonstrate new
positive proof power, not only another rejection.

### Consumer migration

1. `LoopStrengthReduce`: replace its local runtime-definition table and
   `definition_available_at` scan with `ReachingDefinitionAnalysis` queries.
2. SSA scalar promotion: replace `ScalarAliasDef` and its manual
   dominates-all-reads scan with the same analysis. Every rewritten pointer use
   must have a `Unique` reaching definition whose rvalue forms the same target
   address. The SSA builder may
   construct the analysis directly until it is routed through the MIR pass
   manager, but it must use the same public fact type and transfer semantics.

Delete the superseded local proof code in the same migration commits. Preserve
existing conservative rejection for conflicts, entry provenance where a local
definition is required, initial-zero provenance, and indirect clobbers.

This phase migrates SSA pointer provenance only. The existing structural
non-escape classification remains a separate prerequisite and is not credited
as new analysis proof; moving escape classification into a reusable fact is a
later analysis task.

### Frozen samples and assembly target

- Mechanism-positive: the focused MIR case in which `index = i * scale` reaches
  two accesses and a dead second `index` definition occurs afterward.
- Benchmark diagnostic: `Test_Cases/performance/many_mat_cal-2.sy`.
- Legality-negative: the focused ASR merge-conflict/use-before-definition test.
- Pressure/edge: `Test_Cases/h_functional/29_long_line.sy`.

The initial behavior unlock is admitted only if pass stats identify the
reaching-definition rejection and the candidate final assembly removes hot
address materialization or a serial cursor chain with no new frame/spill cost.
If this fact alone produces no assembly change, keep only the behavior-neutral
two-consumer refactor and move the unlock to the next dependent phase.

### Phase 1 evidence ledger

- ASR mechanism-positive, `7187a9d` versus the candidate compiler: final hot
  loop `7 -> 3` instructions; `slliw + slli + lla + add` are replaced by one
  pointer `addi`; load and branch counts are unchanged; neither side spills or
  creates a frame. Artifacts are under
  `temp_result/analysis-first/manual-mir-asr-harness/`.
- SSA sequential same-target address definitions: the parameter-valued case
  lowers from 12 instructions with three data loads, three data stores, and a
  frame to `addiw; ret`, with no memory or frame traffic. Artifacts and the
  exact pipeline are recorded in
  `temp_result/analysis-first/ssa-reaching-benefit/REPORT.md`.
- `many_mat_cal-2.sy` remains byte-identical at this phase. This is evidence of
  no regression, not evidence for the behavior unlock; its remaining address
  work belongs to the dependent affine/stability phases.

### Commit boundaries

1. analysis type, manager/cache/invalidation wiring, and analysis tests;
2. behavior-preserving migration of ASR and SSA promotion with local proof-code
   deletion;
3. a separately admitted behavior unlock, only if final assembly improves.

## Phase 2: value stability and address snapshots

### Missing invariant

Several memory and loop passes approximate stability by rejecting every
address-exposed local or by rescanning a narrow statement shape. The required
fact is whether a value source and its dependencies remain unchanged across a
region, including indirect clobbers.

Extend the shared analysis layer with:

```text
Stability = Stable(ValueSource)
          | DirectlyModified
          | IndirectlyClobbered
          | Consumed
          | Unknown(reason)
```

Required queries:

- `unchanged_between(operand, from, to)`;
- `is_loop_invariant(loop_id, operand)`;
- `address_snapshot(place, point)` and snapshot equality across a region.

Build on Phase 1, `AliasFacts`, MemorySSA, and `RegionMemoryEffects`; do not
recreate local alias or memory walkers.

Migrate at least two consumers, initially store-address reuse and one of LICM,
stencil interior versioning, or small-object value analysis. Delete their
superseded local stability predicates. Target the repeated address reconstruction
visible in `01_mm2.sy`; reject may-alias and unknown-call cases explicitly.

### Phase 2 optimization admission report

1. **Target metric.** In the final RV64GC hot loop, reuse the address already
   formed for a load when the matching store has the same proved snapshot. The
   admitted case must remove one index reload, one shift, and one add per
   iteration without adding a frame, spill/reload, branch, call, or other memory
   operation.
2. **Baseline command and result.** At `2a9b786`, run the focused harness with
   `cargo run --manifest-path
   temp_result/analysis-first/phase2-address-harness/Cargo.toml -- apply
   temp_result/analysis-first/phase2-address-harness/current-loop`. The current
   pass rejects the address-exposed index and produces assembly identical to the
   baseline. A separately forced, legality-prevalidated candidate removes the
   three target instructions. Disabling store-address reuse for `01_mm2.sy` and
   `sl2.sy` produces byte-identical assembly (263 and 253 lines respectively),
   so those programs are no-regression probes, not claimed benefits.
3. **Hot-path evidence.** The focused candidate is a loop-body read/modify/write
   of `data[i]`; the duplicated `lw index; slli; add` sequence executes on every
   iteration. The production call path is the O1 MIR pipeline's
   `memory_cleanup()` group into `ReuseUpdateStoreAddress`.
4. **Cost model.** Capturing the first exact address lengthens one address
   register's live range through the update, but replaces a serial index load,
   scale, and base add before the store. The data load/store and induction
   update remain unchanged.
5. **Expected upper bound.** The maximum demonstrated gain is three hot-loop
   instructions per iteration: one load, one shift, and one add. No setup work
   or branch is expected.
6. **Correctness risks.** A direct dependency definition, an indirect may-alias
   write, an unknown call, a consuming `Move`, a backedge/re-execution, or an
   incomplete memory proof can invalidate the snapshot. Only a shared analysis
   result of `Stable` authorizes the rewrite; every other lattice state rejects.
7. **Benchmark protocol.** Freeze the address-exposed positive harness, an
   intervening alias-write/unknown-call negative, and `29_long_line.sy` as the
   pressure sample. Compare the same flags and complete final RV64GC function
   before and after, counting address-chain instructions, loads/stores, calls,
   branches, frame references, spills, setup, and static footprint. Re-run
   `01_mm2.sy` and `sl2.sy` as byte/code-cost no-regression probes.
8. **Abort condition.** Do not keep the behavior unlock if the actual
   analysis-driven candidate fails to remove the three target instructions, if
   any unknown state is accepted, or if final assembly adds a frame, spill,
   branch, memory operation, longer critical dependency, or disproportionate
   static code. The shared two-consumer analysis refactor may remain only if it
   is behavior preserving and deletes the duplicated proof code.

### Phase 2 evidence ledger

- The shared `ValueStabilityAnalysis` is cached by the MIR analysis manager and
  depends on CFG, alias facts, reaching definitions, and MemorySSA. Its positive
  boundary is an address-exposed scalar whose dynamic snapshot has no direct or
  aliasing clobber in the queried interval; direct definitions, alias stores,
  unknown calls, `Move`, unreachable points, incomplete analysis, and
  memory-valued address dependencies reject.
- The analysis-driven address-reuse candidate is byte-identical to the frozen
  legality-prevalidated upper bound. In `.L_main_bb4`, final RV64GC changes from
  13 to 10 instructions, 4 to 3 loads, and 4 to 3 frame references; stores stay
  at 2 and branches at 1, with no spill. It removes the second index reload,
  shift, and base add. Artifacts are under
  `temp_result/analysis-first/phase2-address-harness/`.
- `01_mm2.sy`, `sl2.sy`, and the `29_long_line.sy` pressure sample remain
  byte-identical to the pre-Phase-2 release baseline (`49bc4fd1...`,
  `5740ba4e...`, and `e79d5825...`). They are no-regression probes, not claimed
  positive beneficiaries of this phase.
- Correctness evidence is the full Rust test suite and `100/100` Docker functional
  cases. Focused producer and consumer coverage includes nested address
  dependencies, half-open interval boundaries, prior versus in-region unknown
  calls, address-exposed-but-unclobbered loop bounds, direct/alias clobbers, and
  memory-valued indices.

## Phase 3: affine and no-wrap proofs

Extend the existing `AffineResolver` and `RangeFacts`; do not add a competing
affine subsystem.

Required facts:

- point-specific affine resolution tied to an exact reaching definition;
- interval facts for every arithmetic node, not only the final expression;
- `prove_i32_no_wrap(expr, point)` with the first unknown or overflowing node;
- expression equivalence across two points, dependent on Phase 2 stability.

Migrate at least two consumers, initially `LoopStrengthReduce` and stencil
interior versioning or loop dependence/access analysis. Remove ASR's duplicated
fact-bound, product-bound, and no-wrap helpers after migration.

Freeze `many_mat_cal-2.sy`, `sl2.sy`, and `transpose2.sy`. A behavior unlock must
remove per-iteration multiply/shift/add address work in final assembly without
adding spills, a longer recurrence dependency, or disproportionate setup code.

### Phase 3 optimization admission report

1. **Target metric.** Reduce final RV64GC instructions used to form affine
   addresses in an innermost loop. Compile time is deliberately outside this
   phase's admission gate.
2. **Baseline command and result.** Compile the frozen point-sensitive index
   probe at `-O1` with simple unrolling disabled, once with loop reduction
   disabled and once enabled. Without the transform, one repeated
   `data[i * scale]` access retains `slliw; slli; add; lw` in the loop body.
3. **Hot-path evidence.** The arithmetic is on every executed iteration of the
   innermost loop and feeds its load address directly. The direct MIR pass
   reports one runtime-stride candidate for the equivalent unique-reaching-def
   case.
4. **Cost model.** One preheader cursor seed and one loop-carried pointer add
   replace the per-iteration i32 scale, byte scale, and base-address add. The
   extra live pointer is capped by a local function budget; compile-time cost
   is not part of the gate.
5. **Expected upper bound.** Remove three address-formation ALU instructions
   per executed iteration while preserving the load, loop branch, and zero
   spill/frame counts.
6. **Correctness risks.** A branch join can select different definitions; an
   identical static definition can re-execute through a backedge; a use may be
   after the induction update; and replacing wrapping i32 arithmetic with a
   wider pointer recurrence changes semantics. Every such state must remain
   `Unknown` or rejected.
7. **Benchmark protocol.** First prove the affine expression and every i32
   arithmetic node at its exact `ProgramPoint`; retain conflicting-definition
   and wrapping negatives. Then compare the positive probe plus
   `many_mat_cal-2.sy`, `sl2.sy`, and `transpose2.sy` at final RV64GC assembly,
   counting hot-loop instructions, branches, memory operations, recurrence
   depth, frame references, spills, and static setup.
8. **Abort condition.** Abort the behavior unlock if the positive probe does
   not remove hot address arithmetic, if any conflict/wrap case gains a cursor,
   or if final assembly adds a spill/frame, memory operation, branch, longer
   recurrence, or disproportionate setup. A behavior-preserving analysis
   refactor may remain only when two consumers use it and the duplicated local
   proof code is deleted.

### Phase 3 implementation status

- `AffineResolver::at_program_point` now follows `ReachingDefinitionAnalysis`
  at each real MIR boundary. `AffineValueFact` records the recovered expression
  and whether every traversed i32 arithmetic node is non-wrapping; conflicts,
  indirect clobbers, calls, `Move`, invalid points, unsupported rvalues, and
  cycles are `Unknown`.
- `RuntimeAffineIndexFact` proves the canonical relation
  `induction * scale + prefix`. Both the original definition chain and each
  synthesized use/seed expression are checked through shared `RangeFacts`
  queries. ASR's local runtime definition walker, product/sum recognizers, and
  interval/no-wrap helpers have been deleted; no legacy fallback can authorize
  a cursor after `Unknown`.
- Loop strength reduction consumes the shared facts for runtime cursors and
  preheader prefix coalescing. Stencil interior versioning resolves coordinates
  at their actual guard points. Stencil intentionally does not require every
  intermediate add/sub to be non-wrapping: it retains the original wrapping
  coordinate prefix, while the interior-domain proof makes the final modular
  value equal to the in-range mathematical value.
- Runtime cursor admission is capped at one cursor per function. This is an
  assembly profitability bound, not a legality proof: admitting two cursors in
  `sl2` initially shortened its hot loop but added one spill/reload pair and two
  frame references. The MIR pressure estimate alone did not predict that
  backend outcome, so it is not used as a legality proof or as a substitute for
  the final assembly gate.
- Against the frozen `1c8129e` release baseline, `many_mat_cal-2` changes from
  274 to 273 whole-function parsed instructions and 27 to 24 instructions in
  hot `.L_main_bb63`; branches drop by one globally, hot shifts/setup/add-like
  work drops, and loads/stores/frame references/spills do not increase. `sl2`
  changes from 211 to 210 whole-function parsed instructions and 105 to 94 in
  hot `.L_main_bb26`; the hot block removes one multiply, four shifts, one
  setup op, and four add-like ops, while branches, loads/stores, frame
  references, and spill counts remain unchanged. `transpose2` and the
  standalone reaching-index probe are byte-identical. Evidence is under
  `temp_result/analysis-first/phase3-final-candidate2/` and
  `temp_result/analysis-first/phase3-final-analysis2/`; the current worktree
  was recompiled and re-emitted to
  `temp_result/analysis-first/phase3-verify-current/` with matching assembly
  and stats hashes. Candidate compiler SHA-256 is
  `ac31e1edf1d8b203b5cc8fe139d1f85fe697e10b8af898d1dac08b1658aa043a`.

## Phase 4: precise memory access facts

Extend MemorySSA with reusable exact access identity and scalar stored-value
snapshots. Byte-range footprints and coverage-driven DSE are separate follow-up
work; they are not credited as complete until an exact overlap/coverage proof
and assembly-positive consumer are admitted.

```text
ExactMemoryUse = { exact_key, exact_key_reaching_def, full_memory_stamp }

StoredValueFact = Proven(ConstValue)
                | Unknown
```

Required queries:

- exact read identity at a program point;
- exact write identity at a program point;
- stored scalar value observed by an exact read, when all reaching exact/global
  and base-channel definitions recursively agree;
- exact clobber identity across CFG joins when supported.

Migrate at least two of local CSE, load/store forwarding, repeated-load
materialization, DSE, and redundant store-back elimination. Delete pass-local
exact-key stamp or value-snapshot walkers only after the shared queries cover
their current negative cases.

Use the scalar-global equal-store diamond as the positive probe and
intervening different-value, one-sided write, copied value, and unknown-call
cases as legality negatives. Use `01_mm2.sy` and `sl2.sy` only as
no-regression pressure/transfer probes for this subphase unless their final
assembly contains the admitted direct-global join shape. The final assembly
target is fewer hot loads or address reconstructions with no replacement spill
traffic or longer load-use chain.

### Phase 4 optimization admission report

1. **Target metric.** Remove a final RV64GC exact-global load and its address
   materialization after a CFG join, then apply the same value fact to repeated
   exact loads/store forwarding. Compile time is outside the gate.
2. **Baseline command and result.** Compile a frozen diamond in which both
   branches store `7` to the same scalar global and the join reads it, using
   `-O1 --verify-each --print-pass-stats`. The current pipeline retains an
   `lla` plus `lw` at the join because MemorySSA records a Phi definition but
   no stored-value meet.
3. **Hot-path evidence.** The join load is executed on every path after the
   branch and directly feeds the return/expression. Existing load/store
   forwarding only propagates a cache into a forward block with one
   predecessor, so the two-path fact is not currently available.
4. **Cost model.** A shared exact-key value snapshot whose incoming values all
   agree replaces the join load with the proved constant. This removes one LSU
   operation and its address formation without introducing a live value,
   branch, or setup sequence.
5. **Expected upper bound.** Remove one `lw` and one global-address materializer
   from the join path. Loads/stores on the predecessor paths and CFG shape stay
   unchanged.
6. **Correctness risks.** Different incoming values, a predecessor without an
   exact write, a may-alias store, an unknown call, an incomplete MemorySSA
   solve, a memory-valued copied operand, or an unstable local snapshot must
   produce `Unknown`. Equal MemorySSA Phi identity alone is not a value proof.
7. **Benchmark protocol.** Freeze the same-constant positive, 7/8 conflict,
   one-sided-write, and unknown-call/alias-clobber cases. Add analysis tests for
   the value lattice and migrate both `LoadStoreForward` and
   `DominatedLoadCse`; compare the positive and `01_mm2.sy`/`sl2.sy` final
   assembly for loads, stores, address setup, frame/spills, branches,
   dependency height, and total instructions.
8. **Abort condition.** Abort the unlock if the positive final assembly is
   unchanged, any negative becomes constant, or any frozen sample gains a
   load/store, frame/spill, branch, longer dependency chain, or disproportionate
   code footprint. Keep an analysis-only refactor only if both consumers use
   the shared fact and their duplicate proof logic is deleted.

### Phase 4a implementation status

- `MemorySsaLite` now exports `ExactMemoryUse`, `ExactMemoryVersion`, and
  `stored_value_before`. `LoadStoreForward` and `DominatedLoadCse` both consume
  the shared exact program-point facts; their pass-local exact-key/stamp structs
  and helper queries were deleted. `DeadStoreElim` consumes the shared
  stored-value fact only for same-value direct-global store deletion.
- `MemorySsaLite::{stored_value_at_use, stored_value_before}` prove only direct
  scalar global constant snapshots. The proof requires complete MemorySSA, an
  exact global key, an `Entry` unknown-memory channel, and recursive agreement
  through both exact-key and precise-base reaching definitions. `Entry`,
  `Unknown`, cycles,
  conflicting Phi incoming values, one-sided writes, unknown calls, may-alias
  clobbers, `Copy`/`Move`, `ZeroInit`, and non-global exact keys return
  `Unknown`.
- `LoadStoreForward` uses the stored-value fact after its ordinary local cache
  misses. The enabled load rewrite is the admitted diamond shape: both
  predecessors store the same constant to the same exact scalar global and the
  join reads it. `DeadStoreElim` uses the same fact before a constant store and
  deletes only a store that writes the already-proved value. Equal MemorySSA Phi
  identity by itself is never used as a value proof.
- Focused correctness tests:
  `cargo test --test mir_analysis memory_ssa -- --nocapture` passes 15/15;
  `cargo test --test mir_passes load_store_forward -- --nocapture` passes
  15/15; `cargo test --test mir_passes dead_store_elim -- --nocapture` passes
  16/16. Positive tests prove the equal-constant join for both load forwarding
  and same-value store deletion; negative tests cover conflicting values,
  missing writes, unknown calls, copied values, and existing alias/cache
  boundaries.
- Final RV64GC evidence is under
  `temp_result/analysis-first/phase4-*`. The positive diamond changes the join
  from `lla` plus `lw` to `li 7`, eliminating the final global load; parsed
  static assembly count changes from 12 to 11, loads from 1 to 0, stores remain
  2, control-transfer instructions remain 3, and frame/spill references remain
  zero. The independent `diamond_global_redundant_store.sy` probe changes from
  14 to 11 static instructions and from 3 to 2 stores by deleting the join
  `li` + `lla` + `sw`; control transfers stay at 3 and frame/spill references
  stay at zero. Conflict, one-sided write, unknown-call, copied-value, and
  conflicting redundant-store negatives are byte-identical to the baseline.
  `01_mm2.sy` and `sl2.sy` are also byte-identical to the baseline in this
  subphase, so they are recorded as no-regression probes, not positive
  beneficiaries.
- Byte-range DSE and partial-overwrite reasoning are outside Phase 4a's exact
  scalar scope. They remain an unadmitted future candidate: no behavior is
  enabled until a separate report proves exact object/range coverage and a
  final-assembly load/store reduction.

## Phase 5: evaluation and scalar-domain facts

### Optimization Admission Report: range-proved evaluation removal

1. **Target metric.** Remove a high-latency `divw` or redundant boolean
   normalization from the final RV64GC hot region. The secondary metrics are
   static hot-region instructions, dependency height, loads/stores, control
   transfers, frame references, and spill/reload evidence. Compile time and
   runtime timing are outside this phase's gate; any final assembly change must
   be strictly favorable in the named categories.
2. **Baseline command and result.** Baseline revision `eb63b550`, compiler
   SHA-256 `8710e1ce5a3505daf604c62f312bad73053d21c86c843738610d1ce38abb548d`.
   `compiler <case>.sy -S -O1 --verify-each --print-pass-stats` retains one
   `divw` per iteration in `proven-dynamic-div.sy`, even though the dominating
   branch proves `divisor > 0`; `joined-boolean.sy` retains one `sltu` after a
   join whose incoming definitions are exactly zero and one. Artifacts are in
   `temp_result/analysis-first/phase5-baseline/`.
3. **Hot-path evidence.** The positive division is inside the loop body on
   every entered iteration. The responsible path is `compile_to_asm -> MIR O1
   -> DeadStoreElim/DeadTempElim -> SSA/LIR -> RV64GC`; both deletion passes
   reject because `core::expr` proves partial i32 operations only from a
   constant RHS. The boolean path is `RangeFacts -> ScalarCanonicalization`;
   the pass-local depth-limited definition matcher cannot prove a value at a
   CFG join.
4. **External cost model.** The division case saves one serial, high-latency
   `divw` per loop iteration and adds no setup, control flow, memory access, or
   live value. The boolean case saves one compare/materialization instruction
   on the return path. Because both rewrites only delete an unused or identity
   computation, register pressure and code footprint can only stay equal or
   fall; final assembly will still be checked for scheduling/RA perturbation.
5. **Expected upper bound.** The positive loop removes all dynamic division
   cost from its body, so the removable fraction for that operation is 100%
   and survives lowering by construction. The join case removes one of two
   scalar instructions on the post-join value path. Both deltas are larger
   than an assembly-noise threshold of zero instructions for this deterministic
   compiler comparison.
6. **Correctness risks.** `Div`/`Rem` require a divisor excluding zero and,
   when `-1` remains possible, a dividend excluding `i32::MIN`. `Shl`/`Shr`
   require every shift amount in `0..32`. Loads, address-memory reads, `Move`,
   malformed op/type pairs, unavailable range states, and incomplete/unknown
   ranges reject. Boolean identities require every incoming value to lie in
   `{0,1}`; a join containing any other value rejects.
7. **Benchmark protocol.** Freeze `proven-dynamic-div.sy` as positive,
   `unknown-dynamic-div.sy` as the zero-divisor negative, and
   `Test_Cases/h_functional/29_long_line.sy` as the pressure edge; use
   `joined-boolean.sy` as the independent scalar-domain positive. Compare the
   baseline binary above with the candidate using identical `-S -O1
   --verify-each --print-pass-stats` commands. Run exact analysis/pass tests,
   focused binaries, full `cargo test`, Docker functional suites, and the
   representative Phase 1-4 assembly probes before committing.
8. **Abort condition.** Abort if any Unknown boundary is optimized, the
   positive `divw`/`sltu` survives, a negative differs, or any frozen sample
   gains a spill/frame reference, load/store, call, branch, longer dependency
   chain, or uncontrolled code footprint. At most one causal implementation
   revision is allowed.

**Patch boundary.** Extend `RangeState`, add a thin proof-bearing evaluation
facade under `src/mir/analysis`, migrate `DeadTempElim`, `DeadStoreElim`, and
`ScalarCanonicalization`, delete the fixed-depth boolean matcher, and add
focused tests in `tests/mir_analysis.rs`, `tests/mir_passes.rs`, and
`tests/mir_riscv.rs`. No new transform, cache kind, or benchmark identity is
introduced.

**Admission: ADMITTED.** The existing O1 path is responsible, the missing
facts are point-sensitive and reusable, and both positive costs survive to
final RV64GC assembly with an exact zero-noise comparison.

Centralize value evaluation legality:

```text
EvalEffects {
    reads_memory,
    consumes_storage,
    may_trap,
}
```

Proof queries admitted by the assembly-positive consumers in this phase:

- `can_discard`;
- `proves_boolean`;
- `proves_nonzero`;
- `proves_valid_shift`.

`can_duplicate` and `can_speculate` are deliberately not exposed as aliases of
`can_discard`: no production consumer or separate final-assembly benefit was
admitted for them. They require their own proof contract when a real consumer
needs weaker or different effects.

Extend `RangeFacts`/the existing value domain for boolean, nonzero, and shift
facts. Use point ranges to prove that dynamic division, remainder, and shifts
are total where possible. Migrate at least two evaluation consumers and two
scalar-domain consumers, then delete fixed-depth boolean-copy matchers and
duplicated discardability/replay predicates.

### Phase 5 implementation status

- `RangeState` now carries independent must-fact lattices for nonzero and
  canonical boolean values plus exact current-value copy equivalence. Direct
  definitions, `ZeroInit`, call destinations, address exposure, and CFG joins
  have explicit kill/meet behavior. Boolean join facts are deliberately
  separate from interval join: an initial implementation widened the generic
  range join to `[0,1]`, changed a loop fixed point, and regressed an admitted
  ASR cursor; the independent lattice restores that final assembly while
  retaining the positive boolean proof.
- `EvaluationFacts::can_discard` is a proof-bearing facade over the exact
  statement-boundary `RangeState`. It proves dynamic i32 `Div`/`Rem` total only
  after excluding zero and `i32::MIN / -1`, and proves shifts only for complete
  RHS range `0..=31`. `Move`, loads, memory-valued operands, missing states,
  and unsupported operations return `Unknown`.
- `DeadTempElim` and `DeadStoreElim` consume point-sensitive evaluation facts;
  `SimpleLoopUnroll` and `LoopOverwriteElimination` consume the same static
  boundary. `ScalarCanonicalization` boolean and bitwise rules consume shared
  boolean facts, and the old depth-eight definition matcher plus the duplicate
  discard predicate were deleted. No benchmark/source-name matcher or
  optimistic fallback was added.
- Focused correctness evidence: `cargo test --test mir_analysis` passes
  130/130; the scalar-canonicalization filter passes 28/28; dynamic division,
  remainder, shift, `Move`, copy-kill, boolean-join, and ASR fixed-point
  boundaries have positive and negative tests. The complete Rust suite passes
  with one test thread. Docker functional suites pass 100/100 and 40/40,
  including `29_long_line`.
- Final RV64GC evidence is under `temp_result/analysis-first/phase5-*`.
  `proven-dynamic-div.sy` changes from 25 to 23 parsed instructions and removes
  the sole hot-loop `divw`; loads remain 3, stores 3, calls 2, branches 4, and
  stack load/store references 2. `joined-boolean.sy` changes from 15 to 14
  instructions by deleting its sole post-join `sltu`; loads remain 2, stores
  2, calls 1, branches 2, and stack load/store references 2. The zero-divisor
  negative is
  byte-identical. `many_mat_cal-2`, `sl2`, `transpose2`, and the 314,782-byte
  `29_long_line` pressure assembly are byte-identical to their last admitted
  pre-Phase-5 versions; `29_long_line` is taken from the Docker h_functional
  assembly artifact because one direct local compile produced stats but no
  `.s` output.
- Final validation commands run:
  `cargo fmt -- --check`, `cargo check --all-targets`,
  `cargo test -- --test-threads=1`,
  `cargo test --test mir_passes loop_address_strength_does_not_use_flat_strided_anchor_for_nested_cowalk -- --exact`,
  Docker functional `Test_Cases/functional` 100/100 PASS, and Docker
  functional `Test_Cases/h_functional` 40/40 PASS.

**Phase 5 result: COMPLETE.** The new facts have positive proof power, multiple
production consumers, deleted local proof code, conservative Unknown behavior,
and deterministic final-assembly wins without offsetting costs.

## Phase 6: guarded fallback, only after proof layers

Runtime versioning is not a substitute for missing analysis. It may be admitted
only for a candidate whose sole remaining unknown is a checkable predicate such
as no-wrap, while CFG, dominance, value stability, alias, clobber, loop exits,
and live-outs are all proved.

The guard must partition all executions into a proved optimized path and an
exact original fallback, preserve zero-trip behavior, and have bounded code and
pressure growth. It requires a separate admission record and two consumers or a
single general loop-versioning facility with two independently tested clients.
Keep it only when final RV64GC assembly shows that hot optimized-path savings
outweigh guard/setup work and neither path adds spill/frame regressions.

### Phase 6 disposition

No candidate was admitted. The implemented proof layers leave unknown cases
unoptimized, and there is no current case whose sole remaining unknown is one
checkable predicate with an assembly-positive guard. Adding versioning without
that evidence would violate this plan's admission and Unknown-reject rules.
Phase 6 therefore closes with no code change; a future candidate requires its
own eight-field admission report.

## Completion status

The selected analysis-first refactor is complete through Phase 5. Phases 1-5
all expose reusable proof facts, migrate multiple consumers, reject unknown
states, and carry focused legality tests plus final RV64GC evidence. Phase 6
correctly adds no fallback because none was admitted. Byte-range/partial-store
reasoning and future guarded transforms are separate, explicitly unadmitted
work rather than incomplete portions of this refactor.

## Per-phase execution checklist

1. Run `git status --short --branch`; record unrelated changes.
2. Trace the public O1 call path, current consumer, rejection reason, cleanup,
   and final assembly cost.
3. Freeze positive, legality-negative, and pressure/edge samples.
4. Write the eight-field Optimization Admission Report with an assembly-only
   profitability protocol.
5. Add the positive analysis test first; confirm it fails for the missing fact.
6. Implement the smallest sound analysis API and manager invalidation.
7. Add negative and boundary analysis tests.
8. Migrate two production consumers and delete their duplicate proof code.
9. Run exact tests and verifiers.
10. Compare final RV64GC hot regions and all offsetting cost categories.
11. Keep, revise once, or abort the behavior unlock.
12. Run focused binaries, formatting, integration correctness, and functional
    suites at the appropriate commit boundary.
13. Review changed files, remaining risk, and `git status`; stage only explicit
    paths and commit with the invariant and assembly evidence in the message.

## Stop conditions

Stop the current behavior unlock when any of these is true:

- the responsible code path or rejection cannot be reproduced;
- legality needs a benchmark identity or syntax-only guess;
- a required fact is `Unknown`, `Conflict`, incomplete, or over budget;
- only one real consumer exists for a proposed abstraction;
- the intended IR change disappears before final assembly;
- final assembly is unchanged or adds an offsetting spill/frame, memory,
  branch, dependency-chain, or uncontrolled code-footprint cost;
- two focused revisions fail to improve the same admitted assembly metric.

Do not report the full goal complete after Phase 1. Mark it complete only after
all selected proof layers have two migrated consumers, their duplicate local
proofs are removed, every enabled behavior passes correctness validation, and
each behavior unlock meets the final-assembly gate.
