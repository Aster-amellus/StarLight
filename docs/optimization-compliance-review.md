# Optimization Compliance and Reduction Review

This review uses the exact `regional/main` revision
`8aa3a3e6197d3d39e5887b1af5116f14928f95bd` as the authoritative baseline. It
does not compare against `origin/main`. A patch's direct parent may also be
measured to attribute a change, but it never replaces `regional/main` as the
acceptance baseline. Performance means the 60 cases in
`Test_Cases/performance`; QEMU is an iteration signal, while BOOM v3 remains
the final target.

## Decision rule

An optimization is forbidden when it selects a rewrite from a benchmark name,
source string, input value, fixed expected result, or an unproved behavior of a
particular environment. A transform is not sample-specialized merely because
only one current benchmark family exercises it. It is admissible when:

1. the candidate is described only by IR, CFG, type, alias, range, dependence,
   target, or profile facts;
2. those facts prove equivalence for every accepted program;
3. profitability uses a target cost model rather than a benchmark identity;
4. missing facts reject the transform;
5. independent shape tests cover both acceptance and rejection.

The source audit found no benchmark-name or input-value dispatch in production
optimization code. `main` lookup is language entry-point handling, and runtime
names such as `getint`/`putint` are ABI installation, not optimization
selection. Benchmark names that remain in `// PERF:` comments identify measured
cost-model evidence; they do not affect control flow.

## Removed from the production compiler

| Mechanism | Reason | Performance evidence |
| --- | --- | --- |
| Presburger/polyhedral analysis, fusion, interchange | About 20.7k production lines and substantial compile-time cost for three current cases; too large for the default pipeline | `many_mat` +0.27%, `transpose` -0.33%, `conv2d` -0.20% in paired 5×3 QEMU runs |
| Bounded MIR SROA | Duplicate narrow aggregate path with no current generated-code effect | 0/60 assemblies changed |
| LIR address hoisting | Duplicated MIR strength reduction and Machine address handling | 21 cases changed; global -0.003%, worst family +0.53%, worst single +1.45% |
| Static Machine DAG scheduling | Large target scheduler without a demonstrated target return | Global -0.175%, worst family +1.45%, worst noisy single +4.15% after removal |
| MIR invariant-load materialization | Narrow clone/materialize path; pass counters understated its effect | Six cases changed, paired range -0.63% to +0.46% |
| First-guard peeling | Specialized CFG clone with negligible measured value | `sort` +0.68%, -0.10%, +1.22% after removal |
| Redundant store-back elimination | Redundant with generic memory cleanup | `transpose` -0.05%, -2.16%, -5.34% after removal |
| Original shared global-anchor search | About 1.3k lines with duplicated regional placement machinery | Its removal exposed a stable `huffman` regression; it was replaced by the smaller generic Machine transform described below |
| Machine frame-guard clone/split | About 600 lines of speculative CFG cloning and post-RA admission | Six changed cases ranged from -1.51% to +0.37% |
| Late boolean CFG/branch canonicalization, dense-if conversion, constant-return call rewrite | None of the four passes changed any function in the 60-case production pipeline after the earlier scalar, ladder, and inlining phases | 60/60 final assemblies unchanged after removing all four passes and the now-empty intervening CFG cleanup |
| Scalar induction-multiply recurrence subpass | The `loop-reduce` child produced no candidate in the 60-case pipeline and duplicated address-strength recurrence rewriting with a separate use-replacement engine | Disabling `STARLIGHT_DISABLE_INDVARS` changed 0/60 final assemblies |
| Late Machine compare/branch fusion | Machine lowering already emits fused integer branches; the post-RA matcher duplicated that lowering rule and never fired | Zero matches across 60 performance and 140 functional/h_functional cases; 60/60 final performance assemblies unchanged after removal |
| Bounded modular-recurrence collapse | The exact `x = (x + C) % D` idiom became inactive after scalar-global promotion was removed, while retaining a private SCEV recognizer and CFG rewrite | Explicit disable changed 0/60 final assemblies and the pass reported zero collapses across all 60 cases |

Polyhedral work is preserved at branch `experiment/polyhedral-8aa3a3e`. The
production backend still retains local compiler-owned global address aliases,
the generic load-use scheduler, and conservative frame planning.

## Retained after ablation

The following mechanisms look narrow from benchmark coverage but cannot be
removed under the performance gate. Their production implementations select
from semantic IR shapes rather than benchmark identity:

| Mechanism | Current trigger | Removal regression | Required treatment |
| --- | --- | --- | --- |
| Tail-exit rewrite | `transpose` | up to +109.9% | Keep; migrate legality to shared loop/SCEV facts |
| Loop overwrite | `crc` | about +123% to +125% | Keep; share region-overwrite analysis with DSE |
| Branchless and bitwise reductions | `huffman` | about +220% to +282% | Keep; express idioms through known-bits/range facts |
| Branch-reduction jam | `matmul` | +5.24% to +9.31% | Keep; converge on a general loop-distribution/jam cost model |
| Carried-store forwarding | `sl` | +3.20% to +14.55% | Keep; consume common MemorySSA clobber queries |
| Loop pure-call CSE | `fft` | +15.7% to +60.5% | Keep; unify with interprocedural purity/value numbering |
| Dead-store elimination | `conv2d` | +286% to +2018% | Keep as general memory infrastructure |
| Repeated-load materialization | `01_mm`, `h-8` | up to +11.6% | Keep; replace local scans with MemorySSA use/clobber facts |
| Repeat-overwrite elimination | `h-10` | +21% to +51% | Keep; generalize as region overwrite/dead-iteration analysis |
| Global-initializer store elimination | `sl` | +11.8% to +15.1% | Keep; retain whole-program observability proof |
| Recursive guard inlining | `sort` | +5.72% to +6.30% | Keep; make it a budgeted partial-inlining policy |
| Stencil interior versioning | `conv2d` | +5.65% to +38.3% | Keep; use exact use-point affine recovery now, and require explicit dependence legality before broadening its transform space |
| Unroll-and-jam | `h-10`, `many_mat` | `many_mat` +105% to +116% | Keep; replace matrix contracts with general nest/dependence facts |
| Machine loop-cursor elimination | Nine families, 27/60 cases, 72 IVs | `many_mat_cal-2` +95.8%, `many_mat_cal-3` +31.8% | Keep; consolidate its three CFG matchers behind one loop-shape adapter |

The bounded power ladder is also retained. A fixed-binary 5×3 ablation measures
about `13.13ms` without it versus `3.22ms` with it on each affected `huffman`
case. Its matcher no longer requires exactly two i32 parameters or a
Param/Temp-only local table: operand roles come from scalar value equations and
unrelated parameters are preserved.

The backend also retains a compact generic global-address anchor transform.
It groups nearby same-section global references, chooses a common dominator
from the Machine CFG, requires RV64GC immediate reach and a static instruction
saving, and rolls back candidates that fail the post-RA pressure audit. It does
not inspect source, symbol, function, or benchmark names. This restored the
stable `huffman` regression caused by deleting the original 1.3k-line search
without restoring that implementation's duplicated infrastructure.

## Reduction result and next boundary

Production Rust source fell from 90,426 physical lines to 63,718 lines (58,114
`tokei` code lines) without crossing the agreed performance gates. Reaching
40,000 physical lines by deleting the retained mechanisms would violate those
gates. The remaining reduction must therefore be behavior-preserving:

1. make dominance, natural-loop shape, SCEV recurrence, MemorySSA clobber, and
   growth/pressure budgets shared services;
2. migrate one retained transform at a time to those services with identical
   MIR/Machine dumps;
3. merge transforms only after their legality contracts are represented by the
   same types;
4. delete the old matcher immediately after equivalence tests pass;
5. run the affected perf families after each migration and all 60 cases at the
   final boundary.

The next high-return refactor is the loop transformation cluster, not frontend,
SSA, register allocation, or emission. In particular, `unroll_and_jam`,
`branch_reduction_jam`, `stencil_interior_versioning`, `repeat_overwrite`, and
`global_scalar_promotion` account for roughly 9.5k physical lines and repeat
CFG/loop legality machinery. They must not be replaced by an unproved generic
pass in one rewrite.

## Frozen baseline for the loop-infrastructure tranche

The next tranche starts from production HEAD
`c390c10b8146e12561ef175404072ded4d31a135`, with `regional/main@8aa3a3e` kept
as the authoritative comparison point. At admission:

- production Rust source is 63,756 physical lines versus 90,426 at
  `regional/main`, a reduction of 26,670 lines;
- the exact full QEMU protocol (`full`, 5 measured process runs, 3 benchmark
  iterations, one warmup, median wall time) passes all 60 performance cases for
  both compilers;
- the QEMU score geomean is 125.55 for `regional/main` and 125.52 for the
  starting HEAD, a difference of -0.03 percentage points and not a BOOM
  performance claim;
- aggregate MIR leaf-pass executions fell from 6,540 to 5,820, measured leaf
  time from 956,030 us to 585,098 us, and analysis builds from 6,036 to 2,856.

The tranche gate is: all 60 cases remain correct, stable per-case QEMU
regressions stay within 5%, score geomean within 2%, and MIR leaf time and
analysis builds within 5%. At that historical tranche,
`loop-modular-recurrence-collapse` had to retain three collapses and the bitwise
reduction path had to retain 21 collapses. Any
behavioral phase that crosses a gate is reverted independently; analysis types
and precise invalidation may remain when they are behavior-preserving.

The admitted implementation order is:

1. make loop-simplify describe a unique structural latch instead of requiring
   every unique backedge to be wrapped in an empty `goto` block, while retaining
   true multiple-backedge merging;
2. return function-local CFG changes from loop-simplify;
3. centralize loop-exit liveness and address observability queries, then migrate
   one retained consumer at a time;
4. centralize exact use-point affine expression recovery for loop transforms;
5. remove only analysis/cache surfaces that have no production legality
   consumer after those migrations.

This is infrastructure work, not an arbitrary affine scheduler. The complete
polyhedral experiment remains isolated on `experiment/polyhedral-8aa3a3e`.

The loop-form phase completed with 60/60 verified performance compilations.
Relative to its direct parent, latch bridges inserted by `loop-simplify` fell
from 27 to 18, the new structural-form counter recorded nine unique non-`goto`
latches, and aggregate analysis builds fell from 2,856 to 2,838. Modular
recurrence and bitwise reduction retained three and 21 collapses respectively.
All 60 final assemblies happened to remain identical in this phase; that is
validation evidence, not a requirement imposed on later phases.

The exit-observability phase then moved tail-exit, repeat-overwrite, bitwise
reduction, and modular recurrence to one lazy function-level `LoopExitFacts`.
It also deleted SCEV's duplicate loop-local definition counter and
branch-jam's duplicate address-root walker. Production Rust fell from 63,781
to 63,770 physical lines across this phase. All 60 verified compilations,
normalized pass counters, and final assemblies matched the preceding phase;
modular and bitwise collapses remained three and 21, and analysis builds
remained 2,838.

The use-point affine phase moved stencil coordinate recovery into the shared
`AffineResolver`. Its contract accepts only i32 constants, caller-approved
variables, `Copy(Local)`, and i32 add/sub chains; same-block definitions must
precede the use, while cross-block values must be unique dominating constants.
It is explicitly not a memory-dependence, no-wrap, or reordering proof. The
unused `LoopAccessAnalysis` cache and its GCD-only dependence facade were then
removed: their only production consumer was an LSR diagnostic counter, while
LSR's actual candidate, legality, and cost model already use its own
`AffineIndex`. Production Rust fell from 63,770 to 63,292 physical lines.
Across all 60 verified performance compilations, MIR leaf executions remained
5,820, measured leaf time changed from 580,668 us to 577,369 us, and analysis
builds fell from 2,838 to 2,751. All non-analysis normalized pass counters
matched; modular and bitwise collapses remained three and 21. Final assemblies
also matched the preceding phase, so its already measured QEMU result applies
byte-for-byte; assembly identity was evidence for this migration, not a
constraint on future behavior-changing optimization phases.

## Shared counted-loop migration

The first behavior-preserving loop-infrastructure tranche is complete:

- `ScevAnalysis` retains scalar `{start,+,step}` recurrences only.
- `mir::core::loop_shape::analyze_counted_loop` builds a normalized
  `CountedLoop` on demand for one natural loop. The fact contains control
  blocks, induction start/step, normalized predicate and bound, comparison
  orientation, branch polarity, and boolean-wrapper form.
- `unroll_and_jam`, `branch_reduction_jam`,
  `stencil_interior_versioning`, `repeat_overwrite`, and `simple_unroll`
  consume that fact instead of independently rediscovering the same header,
  preheader, latch, comparison, and AddRec relationships.
- Exact-shape queries remain separate from normalized facts. This lets a pass
  preserve its old candidate set while other clients use reversed comparisons
  or harmless scalar header prefixes/suffixes.
- Analysis tests cover direct, copied, and `!= 0` guards, reversed operand
  order, scalar header prefixes, harmless suffixes, and condition
  redefinition.

Relative to the frozen 63,718-line worktree baseline, production Rust source is
63,668 physical lines after this tranche. All 60 performance assemblies,
representative optimized MIR dumps, and normalized pass counters are identical
to the frozen baseline. Functional validation is 100/100 and h_functional is
40/40.

The pass-infrastructure and explicit-schedule tranche leaves production Rust at
64,227 physical lines. The increase from the earlier 63,668-line checkpoint is
the net cost of precise function-local outcomes, on-demand loop-shape plumbing,
and the performance-required generic Machine global anchor after deleting the
separate scalar-strength pass and the whole-loop fixed point. Against
`880a394`, the current tree is still 26,200 production lines smaller.

The next safe tranche is `global_scalar_promotion` and the tail-exit/overwrite
cluster. Admission requires a shared exit-region and MemorySSA clobber query
before deleting their local scans. Machine loop-cursor consolidation is a
separate backend tranche because its CFG shapes and register-pressure gates are
not scalar SCEV facts. The remaining distance to 40,000 lines is 24,227 lines;
it cannot be closed by deleting retained passes without new ablation evidence.

The square-nest tranche connected the existing counted-loop and loop-closed
value infrastructure to three retained transforms. `SquareCountedLoopNest`
now proves two exact forward loops have unique plain latches, zero-based unit
inductions, the same stable bound, perfect control connectivity, and explicit
input/carried/output contracts. Reduction unroll-and-jam, branch-reduction jam,
and both square pairs in stencil versioning consume that fact; their private
preheader/latch/domain checks and branch-jam's separate exit-liveness scan were
removed. All 99 targeted MIR analysis/transform tests passed and all 60
performance assemblies matched the direct baseline.

The unroll-and-jam dispatch tranche removed the `f32 multiply plus store`
appearance probe that previously selected the pointwise candidate family.
Reduction and pointwise candidates now run their complete structural, affine,
dependence, and pressure proofs. The production suite still records six
rewrites, including three pointwise rewrites, and all 60 assemblies match the
direct baseline.

The perfect-nest tranche split shared loop legality into a general perfectly
connected counted nest and a square-domain query layered above it. Triangular
pointwise jam now consumes the shared preheader, latch, stable-bound, block-set,
definition-set, and loop-closed value contracts; it no longer rebuilds those
facts or a private exit-liveness result.

The branch-reduction schedule tranche replaced its 18-block first-true state
machine with a 12-block predicated schedule. This is not input-pattern
speculation: the matcher proves the predicate-common and reduction-common
accesses have the same affine offset, element type, and complete static object
shape. Because the predicate-common load is must-execute in every original
inner iteration, that proof makes the single shared reduction load valid at the
same program point; unknown or unequal shapes are rejected. All 16 predicate
masks are covered by a CFG test, including exactly-once execution of each
selected lane and scalar-tail partitioning. Against `77f0ae9`, reverse-order
QEMU medians for matmul1/2/3 changed from 72.133/166.816/111.712 ms to
69.114/156.471/107.976 ms, respectively.

The SSA loop-closure tranche fixed a hidden LCSSA violation in global CSE.
Previously, a loop-invariant expression first materialized inside a loop could
dominate the exit, causing CSE to replace an equivalent outside computation
with the loop-defined SSA value directly. The builder's LoopExit phis therefore
did not provide a stable boundary across cleanup. Natural-loop discovery now
lives in the shared SSA analysis module and is consumed by both the verifier
and CSE. An available expression may be reused only when the use remains in
every loop containing its definition. A source-independent regression failed
before the fix, and `fft0` with global promotion disabled now passes every SSA
verifier hook. With the normal pipeline, all 60 verified performance assemblies
remain byte-identical to `78069fa`.

The following loop-structure tranche made the late MIR pipeline establish its
contract at the actual consumer. `InlineSmall` can expose loops after the loop
optimizer's internal canonicalization, so `LoopSimplify` now runs immediately
before scalar-global promotion. The promotion pass consumes
`LoopSimplifyForm` instead of duplicating preheader, latch, entry, and dedicated
exit discovery; its function-entry preheader synthesis and the performance
suite's zero-hit guaranteed-boundary lowering were removed. All 60 performance
cases passed every MIR/SSA/LIR verifier, and their assemblies remained
byte-identical to `2e92759`.

Stencil versioning no longer encodes idempotence in a compiler-generated local
name. It recognizes the structural slow-path signature created by the
transform—an empty loop-entry bridge reached by the two-stage version
dispatch—while local names remain diagnostics only. The two-independent-nest
test still versions one original nest per invocation and rejects a third
invocation; all three verified `conv2d` assemblies match `ebd6545`.

The affine-role tranche moved the shared matrix-loop equations out of
branch-reduction jam and reduction unroll-and-jam. Both transforms now ask
`row_lane_access_pattern` to classify
`output = row + outer`, `common = row + inner`, and
`lane = outer + stride * inner`, independent of operand order and local names.
The result is deliberately not a legality proof: each consumer still checks
element type, object identity and dimensions, alias precision, cross-access
root relationships, pressure, and cross-iteration dependence. The dedicated
analysis test covers both operand orders and rejects a row defined inside the
transform region; 39 transform tests pass. All 60 performance inputs passed
every MIR/SSA/LIR verifier and produced assemblies byte-identical to the
preceding stage. Production Rust remains 60,887 physical lines: the shared
analysis exactly offsets the deleted private matchers.

The loop-boundary tranche made both overwrite transforms consume the same
canonical loop boundary used by SSA construction. `repeat_overwrite` now
requires `LoopSimplifyForm` and asks `LoopValueContract` whether each
loop-defined scalar is address-exposed or live on the dedicated exit; its
separate region-level `all_unobservable_out` API was deleted. The early
readonly-call overwrite consumer exposed a real scheduling dependency: placing
the same form requirement before its producer removed all three `crc`
rewrites. The pipeline now runs `LoopSimplify` immediately before that
consumer, restoring the rewrites without reinstating a private boundary scan.
All 60 verifier-enabled performance compilations match `6b90031`. Across the
same suite, timed pass entries increased from 6,630 to 6,690, measured pass
time from 926,797 us to 930,421 us (+0.39%), and analysis builds from 3,819 to
3,828 (+0.24%), all inside the 5% infrastructure gate. Production Rust is
60,873 physical lines.

The scalar-global boundary tranche removed the separate `MemoryPhiRegion`
rewrite from `global_scalar_promotion`. It recognized one exact combination of
a direct-global loop-header MemoryPhi, an already materialized preheader load,
a single dedicated exit, and a fixed exit-normalization order. Across all 60
performance cases that path fired only for `conv2d-1/2/3`; the existing generic
guarded promotion already proves the zero-trip path, productive activation
edges, and exact writeback exits for the same loops.

The retained lowering now always uses that guarded boundary contract. This
deletes 474 production lines while preserving all target-loop replacements and
the later modular-recurrence collapse. Against `2ffcaad`, 57/60 final
performance assemblies are byte-identical. Each changed `conv2d` assembly adds
exactly one loop-boundary `lw` and one loop-boundary `sw`, with no change in
calls, branches, or multiply/divide/remainder counts. Matched 5-run ×
3-iteration QEMU medians show slowdowns of 0.8% to 1.6% across the three cases,
below the declared 5% abort threshold. Production Rust is 60,332 physical
lines, 29,762 below `regional/main` and 20,332 above the 40,000-line target.

The following MemorySSA representation tranche removed the explicit
`MemoryPhi` object graph after its only production inspector disappeared.
Load forwarding and repeated-load materialization consume only stable
`ReachingMemoryDef` equality, so the solver still assigns one monotone join ID
per `(block, channel)` but no longer stores incoming sources, block/key
metadata, or operand-cell accounting in the analysis snapshot. Diamond,
loop-backedge, function-entry-loop, unknown-call, unreachable-predecessor, and
cross-key tests retain the version-separation contract. All 60 pass-counter
files and final performance assemblies are identical to `ed51e0a`. This removes
96 production lines and leaves 60,236 physical Rust lines under `src/`.

The tail-exit tranche removed the unused affine-bound projection submechanism.
Across the 60 performance cases its `tightened_bounds` counter was zero, while
the retained control-flow redirect fired three times in `transpose-0/1/2`.
Disabling the entire pass adds three static instructions in each of those
assemblies and removes a hot-path branch/stride calculation optimization, so
the pass itself remains performance-admitted. The retained rewrite uses only
the dominating counted-loop comparison, a monotone non-wrapping induction
step, exact guard shape, alias precision, and the shared loop-exit value
contract; it no longer discovers an inner loop or synthesizes a one-time
projected bound. Twelve focused legality tests cover live and address-exposed
state, re-entry, wrapping, effectful bridges, and bound mutation. This removes
310 production lines and leaves 59,926 physical Rust lines under `src/`.

The carried-store legality tranche removed that transform's private
statement-by-statement alias walker. `RegionMemoryEffects` can now summarize
complete MemorySSA events while excluding one operation whose full semantics
the caller has separately validated. Carried-store forwarding uses that query
for all competing loop clobbers while retaining its exact must-store proof;
incomplete MemorySSA, unknown calls/stores, zero-init, and may-alias writes
still fail closed. Its three focused rewrite/alias/pressure tests and the
shared summary tests pass. All 60 verifier-enabled performance assemblies and
all non-analysis counters match `03537a7`; MemorySSA builds rise from 315 to
351 and total analysis builds from 3,834 to 3,870 (+0.94%), below the 5%
infrastructure gate. This removes 14 production lines and leaves 59,912
physical Rust lines under `src/`.

The path-induction tranche moved one general canonicalization responsibility
into `LoopSimplify`: when every internal predecessor of an empty common latch
ends by committing the same affine `iv + constant` recurrence, the commits are
sunk to the latch. The proof follows block-local copy chains without a fixed
depth and rejects unequal steps, different IVs, non-goto paths, or non-common
latches. `LoopTailExit` now consumes the resulting shared SCEV `CountedLoop`
instead of rebuilding the header comparison and skip-path recurrence itself;
it retains only tail-specific purity, alias, re-entry, and exit-observability
checks.

All 60 performance inputs pass every MIR/SSA/LIR verifier. The canonicalization
fires in nine loops, the three `transpose` tail redirects remain, and 54/60
assemblies match `c207321`; the six changed `01_mm*` and `h-1-*` assemblies
remove two to three static instructions. Matched full-profile QEMU runs
(5 measured batches, 3 executions per batch, 1 warmup) improve all six changed
cases by 0.057% to 6.189%, with a 1.571% geometric-mean speedup. This removes
14 production lines overall; aggregate analysis builds fall from 3,870 to
3,855. Production remains 59,898 physical Rust lines under
`src/`, 30,528 below `regional/main` and 19,898 above the 40,000-line target.

The scalar-replay tranche replaced four private definitions of cloneable
scalar work with one explicit policy in the scalar-transfer infrastructure.
Tail deletion, cloned loop-entry guards, stencil fast paths, and scalar-global
promotion retain distinct rules for local addresses, direct globals, and
consuming moves, but now share the requirement that an integer operation be
total before it can be deleted or executed on an additional path. In
particular, dynamic or zero divisors, `-1` divisors with a possible
`INT_MIN` dividend, and unproved shift amounts are no longer speculated.
A loop pure-call regression covers the zero-trip division case. All 60
performance assemblies match `9b72fba`; only the rejection classification for
two `h-9` candidates changed, with no rewrite-count change. Production Rust is
53,293 code lines by `cloc`, 18 below the direct baseline.

The replay-definition tranche made scalar-global promotion consume
`LocalAccessCounts` definition sites instead of rescanning every statement and
call destination into a private count map. A cloned definition guard is stable
only when each destination has that exact unique function-wide definition and
each guard-local use is dominated by an earlier definition. The 20 focused
promotion tests pass, and all 60 performance assemblies and pass counters match
`364273c`. Production Rust is 53,287 code lines by `cloc`.

The Machine CFG edge tranche moved the complete explicit-successor scan into
`MachineBlock`. Frame planning, loop rotation, invariant hoisting, and all
loop-cursor shapes now use the same distinction between every explicit
branch/jump-table edge and the bounded terminator bundle consumed by liveness.
This removes four copies of sparse-switch handling without weakening their
fail-closed CFG checks. All 134 backend tests pass, and all 60 performance
assemblies and pass counters match `ddec662`. Production Rust is 53,197 code
lines by `cloc`, 90 below the direct baseline.

The Machine predecessor tranche built the full-function predecessor relation
once from that shared explicit-successor contract. Loop rotation, invariant
hoisting, and loop-cursor recognition now consume the same relation instead of
maintaining three dense or sparse constructors. This deliberately remains
separate from `MachineCfgFacts`: the latter is a reachable-CFG analysis, while
these transforms historically inspect every machine block and must not
silently stop processing unreachable regions. All 134 backend tests pass, and
all 60 verifier-enabled performance assemblies and pass counters match
`6db507f`. Production Rust is 53,160 code lines by `cloc`, 37 below the direct
baseline.

The Machine bounded-CFG tranche made spill weighting consume the same CFG
facts as legality transforms without conflating their contracts. Strict
consumers still reject an explicit branch edge that liveness cannot represent;
register allocation requests the bounded terminator CFG directly. Both modes
now share predecessor, reachability, dominator, and natural-loop construction.
Reachable-block dominance filters unreachable predecessors, while the
historical unreachable-self-loop weight remains intact. Focused tests pin both
that behavior and sparse-switch weighting. All 134 backend tests pass, and all
60 verifier-enabled performance assemblies and pass counters match `05c9041`.
Production Rust is 53,111 code lines by `cloc`, 49 below the direct baseline.

The Machine loop-query tranche moved `MachineCfgFacts` out of frame planning
and made it the common owner of natural-loop closure, topological traversal
with one omitted backedge, and unique copy-only split-latch recognition.
Loop rotation, copy coalescing, loop-cursor elimination, invariant hoisting,
frame planning, global anchoring, and register allocation now consume the same
bounded CFG contract instead of rebuilding loop regions in four passes. The
134 backend tests pass, and all 60 verifier-enabled performance assemblies
match `696cc54`. Production Rust is 50,236 code lines by `cloc`, 157 below the
direct baseline.

The classic-loop boundary tranche made global-load hoisting, LICM, and address
strength reduction consume `LoopSimplifyForm` directly. Their preheader,
structural latch, region membership, and dedicated exits now come from the
same contract that gates loop-exit phi construction; none rebuilds a partial
loop boundary from `NaturalLoop`. The loop optimizer already runs
`LoopSimplify` immediately before these consumers. All 62 focused global-hoist,
LICM, and address-strength tests pass, and all 60 verifier-enabled performance
assemblies and pass counters match `55f2b16`. Production Rust is 53,092 code
lines by `cloc`, 19 below the direct baseline.

The direct-global traversal tranche replaced `LoopGlobalValueHoist`'s private
statement/rvalue/place/terminator walker with the mapper already used by
scalar-global promotion. Returning a replacement local rewrites a direct
scalar-global value operand; returning `None` observes it. Both modes preserve
global address roots, indexed bases, assignment destinations, and call
destinations while still visiting value-producing index operands. The 29
focused hoist/promotion tests pass, and all 60 verifier-enabled performance
assemblies and pass counters match `b959376`. Production Rust is 52,992 code
lines by `cloc`, 100 below the direct baseline.

The mutable-place-root tranche separated statement evaluation order from
address-rewrite policy. Static affine ASR still owns its required
full-address-first and post-order normalization, while runtime-stride ASR
retains exact pre-order target matching; both now use one core dispatcher for
assignment targets, rvalues, store operands, and zero-init targets. A focused
test pins root order and write/value context, all 42 address-strength tests
pass, and all 60 verifier-enabled performance assemblies and pass counters
match `b7d1133`. Production Rust is 52,980 code lines by `cloc`.

The cursor-admission tranche replaced three overlapping ASR booleans with one
profitability proof per candidate. Independently profitable streams win first;
otherwise a cursor is admitted by exactly one mixed cohort, exact pair, or
must-execute streaming-store rule. A new anchored-pair regression prevents the
same two live ranges from being pressure-gated and counted as both mixed and
paired. All 43 address-strength tests pass, and all 60 verifier-enabled
performance assemblies and pass counters match `606b5ea`. Production Rust is
52,969 code lines by `cloc`.

The optional-cursor pressure tranche replaced three admission-specific gates
with one aggregate live-range budget. Streaming-store control legality remains
separate, but every optional cursor now contributes to the same projected
integer pressure and at most one whole-function liveness fixed point is built
per loop. The old pressure diagnostics collapse to `optional_cursor_*`; across
the 60 performance inputs the 12 affected counter files retain identical
values under the new names, and every generated assembly matches `532a312`.
All 43 address-strength tests pass. Production Rust is 52,941 code lines by
`cloc`.

The recursive-loop admission tranche removed the partial inliner's private
header matcher and bounded scalar-constant interpreter. Recursive guard
profitability now accepts only the shared `CountedLoop` model's exact forward
less-than guard, unit recurrence, plain preheader, constant start, and constant
bound; an address-exposed induction still rejects the proof. This keeps the
target cost model and rewrite independent of function or benchmark identity
while making LoopSimplify/SCEV the single source of trip-count legality. All 14
recursive-guard tests pass, and all 60 verifier-enabled performance assemblies
and pass counters match `2f7f4b8`. Production Rust is 52,736 code lines by
`cloc`.

The Machine cursor-recurrence tranche replaced separate self-loop and
split-latch pointer matchers with one typed `(current, next, positive step)`
recurrence proof. A shape supplies the update block, copy-latch block,
preheader anchor, and control branch; the common proof retains each form's
relative instruction-order constraints, unique definitions, exact copy use,
pointer width, and reaching initializer. All 23 cursor tests and all 134
backend tests pass, while all 60 verifier-enabled performance assemblies and
pass counters match `0652ee2`. Production Rust is 52,666 code lines by `cloc`.

The Machine control-recurrence tranche likewise models the scalar IV as one
zero-seeded `current -> next -> latch-copy` recurrence. A typed branch role
states whether the loop guard consumes `current` or `next`; each role retains
its exact use set while sharing definition, instruction-order, reaching-seed,
and type proofs. Dynamic scaled bounds and constant trip displacements also
share one pointer-width-preserving end-address builder. All 23 cursor tests
pass, and all 60 verifier-enabled performance assemblies and pass counters
match `b20b61b`. Production Rust is 52,650 code lines by `cloc`.

The unroll-and-jam control tranche keeps the separately proved reduction and
pointwise memory semantics, but gives both one grouped-loop control contract
and one inner header/body/latch builder. Lane state is represented as a fixed
four-lane schedule; the pointwise overflow-safe guard chain is generated from
that schedule instead of spelling four blocks independently. The `many_mat`
reduction path and `h-10` pointwise path retain identical MIR, pass counters,
and final assembly across all 60 performance inputs relative to `eab5623`.
All 19 focused unroll-and-jam tests pass. Production Rust is 52,609 code lines
by `cloc`.

The branch-jam lane tranche replaced the factor-four rewriter's separately
named lane-one/two/three locals, predicates, reductions, and outputs with one
fixed-width lane schedule. Its crossed-access matcher, constant-trip
amortization gate, alias proof, scalar tail, and pressure budget are unchanged.
All 21 focused branch-jam tests pass, and all 60 verifier-enabled performance
assemblies and pass counters match `936a8ef`. Production Rust is 52,598 code
lines by `cloc`.

The ASR affine-prefix tranche removed its private `PrefixOffset` arithmetic and
two hand-written add/sub propagation loops. Cursor seeding and loop-body
neighbor reuse now query the shared overflow-aware `AffineResolver` at their
distinct semantic boundaries: the preheader seed expands local temporaries,
while loop-body resolution keeps loop-invariant locals as symbolic roots and
requires loop-local definitions to dominate the query. Constant cursor deltas
are obtained by subtracting normalized `AffineExpr` values. All 43 focused ASR
tests and the full test suite pass; all 60 verifier-enabled performance
assemblies and pass counters match `7ce150b`. Production Rust is 52,481 code
lines by `cloc`, 117 below the direct baseline.

The ASR affine-index tranche removed the pass-local fixed-point expression
interpreter. `AffineResolver` now handles constant-scaled multiplication in
addition to add/sub chains, and ASR decomposes its result by coefficient into
a positive induction scale, an optional unit-coefficient loop-invariant local,
and an i32 constant. Definition order and cross-block use are therefore checked
by the shared dominator-aware resolver. ASR also no longer treats a memory
operand as a stable scalar prefix without MemorySSA proof, and it leaves
loop-defined address bases to the preceding LICM contract instead of guessing
invariance from a whole-function scan. All 43 focused ASR tests, the full test
suite, and all 60 verifier-enabled performance cases pass; assemblies and pass
counters match `afa5ae9`. Production Rust is 52,319 code lines by `cloc`, 162
below the direct baseline.

The scalar-global promotion retirement tranche removes the stable pass, its
pipeline wiring, and its dedicated seed/guard/commit CFG test machinery.
Current-baseline static ablation found assembly changes in 15 of 60 performance
inputs. Those 15 inputs were then measured in baseline / disabled / baseline
order with one warmup and three QEMU samples per run; all outputs matched their
oracles, while the disabled SysY median relative to the mean of the surrounding
baselines ranged only from `-0.86%` to `+0.38%`. That is benchmark noise, not
evidence for maintaining a 1,281-line transform that also increased static
code. Read-only scalar-global reuse remains in `LoopGlobalValueHoist`, and
dominance-qualified memory reuse remains in the MemorySSA cleanup passes.
This isolated result supersedes earlier combined A/B attribution involving
promotion and Machine LICM.

The rejection-schema tranche replaces eleven pass-local enum/class/name
mapping implementations with one declaration in the shared counter
infrastructure. It preserves typed reasons and lets branch-jam, stencil, and
unroll-and-jam retain their specific-counter-only diagnostics. Against direct
baseline `730c6ae`, the full Rust suite passes and all 60 verifier-enabled
performance assemblies and complete pass-stat outputs are byte-identical.
Production Rust falls from 51,157 to 50,981 `cloc` code lines.

The modular-recurrence retirement tranche supersedes the historical retained
classification above. Its old `conv2d` effect depended on scalar-global
promotion first creating a local recurrence. After that producer was retired,
an isolated disable changed 0/60 performance assemblies and the pass reported
zero collapses. The exact-idiom pass, its private `ScevModRec` recognizer, and
their dedicated fixtures therefore no longer met the optimization admission
gate. General add recurrences, range facts, `LoopSimplifyForm`, and
`LoopValueContract` remain available to shape-independent loop transforms.
All Rust tests pass, Docker functional and h_functional pass `100/100` and
`40/40`, and all 60 verifier-enabled performance compilations reproduce the
`a80f447` assembly. After removing only the retired pass section, all other
pass counters match; aggregate analysis builds fall from 3,492 to 3,411 and
cache-hit queries from 15,693 to 14,724.

The read-place traversal tranche then centralizes the MIR distinction between
address inputs and actual memory reads. MemorySSA event construction, DSE read
kills, and repeat-overwrite legality now consume the same source-order visitor
instead of three recursive Rvalue/Operand/Place walkers. Against `10fb489`,
the full Rust suite and Docker `100/100 + 40/40` oracles pass; all 60
verifier-enabled performance assemblies and complete pass statistics are
byte-identical. Production Rust falls from 50,430 to 50,329 `cloc` code lines.

The indexed memory-value-numbering tranche retires the separate
`MaterializeRepeatedLoads` pass. `DominatedLoadCse` now keys both scalar-global
and indexed loads by exact `MemoryKey` plus the complete MemorySSA stamp, and
tracks every local used by an address. A local redefinition invalidates the
cached value; crossing a natural-loop header additionally drops values whose
addresses depend on any loop-defined local, preserving MIR's non-SSA local
semantics on backedges. The migrated positive and negative tests cover unique
forward paths, loop entries, no-alias and may-alias stores, calls, and
loop-variant addresses. Against `b96548e`, the full Rust suite and Docker
`100/100 + 40/40` oracles pass, and all 60 verifier-enabled performance
assemblies are byte-identical. Production Rust falls from 50,768 to 50,419
`cloc` code lines.

The Machine split-cursor retirement tranche keeps the general
zero-trip-guarded self-loop control-IV elimination but deletes its separate
constant split-latch and regional branch-DAG matchers. On the current baseline
those paths affect only `matmul1/2/3`; two order-reversed complete measurements
show disabled deltas of `+0.40%/+0.95%/-1.83%` and
`+0.75%/+1.27%/-1.85%`, with no stable 2% regression and a near-neutral
family result. The retained path still covers the proven `many_mat`, `01_mm`,
and other self-loop gains without benchmark-name or input dispatch. The full
Rust suite and Docker `100/100 + 40/40` oracles pass; all 60 verifier-enabled
performance assemblies match the measured split-disabled compiler. Production
Rust falls from 50,004 to 49,505 `cloc` code lines.

The Machine assembly-cleanup retirement tranche removes register-name parsing,
textual def/use guesses, and duplicated move/address/store matchers from the
assembly layer. Block fallthrough is resolved from Machine block identity;
post-schedule producer copies, zero stores, and address offsets use typed
operands plus full physical CFG liveness. Encodable frame references are
finalized only after the saved-register set is fixed. Unknown offsets, live
address temporaries, and store-value/address aliasing reject the fold. The
remaining textual step only relaxes compiler-generated long-branch trampolines
using final byte distance.

Against direct baseline `f98043a`, 54/60 performance assemblies are identical;
`01_mm1/2/3` and `crypto-1/2/3` only remove dead zero materializations. The
five-batch, three-measurement, one-warmup median-wall protocol changes those
six StarLight times by `-0.92%/-0.71%/-0.53%/+0.39%/+0.45%/+0.03%`,
respectively. No regression reaches 1%. The full Rust suite, Docker
`100/100 + 40/40`, and all 60 verifier-enabled compilations pass. Production
Rust falls from 49,505 to 49,435 `cloc` code lines.
