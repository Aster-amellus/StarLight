# Shape-Driven Optimization Catalog

## Contents

- How to use this catalog
- Selection priority
- Cross-cutting proof requirements
- Affine nested memory loops
- Scalar recurrences and address formation
- Helper-heavy and call-heavy code
- Branch ladders and boolean noise
- Memory redundancy and motion
- Scalar redundancy, GVN, and PRE
- Division, remainder, and bit arithmetic
- Register-pressure and long-expression shapes
- Machine scheduling and block layout
- Aggregate/object promotion
- Advanced optimization readiness
- Pass strictification checklist

## How to use this catalog

This catalog maps testcase **shapes** to general compiler predicates. It does not prescribe benchmark-specific behavior.

For each performance symptom:

1. identify the dominant final-assembly/runtime cost;
2. state the general IR and Machine shape that produces it;
3. inspect the current responsible pass and rejection reason;
4. choose one strictification or one new analysis/transform;
5. prove legality with compiler facts;
6. estimate benefit externally;
7. validate on positive, negative, and pressure examples.

Names such as `01_mm`, `huffman`, or `29_long_line` may select diagnostic sources. They must never appear in compiler candidate predicates.

## Selection priority

Prefer work in this order:

1. **Fix a correctness or lowering defect** that prevents intended code generation.
2. **Expose an existing pass** by adding the missing canonicalization or cleanup.
3. **Strictify an existing pass** by improving candidate discovery, proof precision, rejection taxonomy, or pressure/growth guards.
4. **Add an analysis fact** shared by more than one legal transform.
5. **Add one new transform** when existing infrastructure cannot express it.
6. **Add an advanced multi-loop or global transform** only after its complete analysis stack exists.

Do not introduce a parallel “advanced” path that bypasses the canonical O1 pipeline. A partial implementation keeps the canonical pass name and encodes supported invariants in tests, counters, and verification.

## Cross-cutting proof requirements

| Rewrite class | Minimum proof |
| --- | --- |
| algebraic identity | exact integer/float semantics, overflow/div-zero/NaN rules as applicable |
| branch folding/threading | dominance plus path/range fact; CFG and phi repair |
| load elimination/forwarding | same memory key, dominance, no intervening may-alias clobber |
| store removal | no observable read before overwrite; call/escape effects accounted for |
| code motion | operands available, side-effect order preserved, alias/clobber proof |
| loop recurrence | recognized IV/update, stable loop shape, safe arithmetic, exit/live-out repair |
| iteration reordering | affine/access model plus loop-carried dependence proof |
| call transform | ABI/value semantics, recursion/address-taken behavior, bounded growth |
| Machine combine/motion | physical/fixed/implicit operands, register class, liveness, calls, memory order |

Unknown base, symbolic overlap, unknown call effect, affine overflow, unsupported exit, or physical-register uncertainty is a legality rejection—not a low-profit candidate.

## Affine nested memory loops

### General recognition

- a natural loop nest with understood headers, latches, preheaders, exits, and parent/child order;
- indexed memory accesses expressible as affine functions of one or more induction variables;
- known base objects and element sizes;
- analyzable call and memory effects;
- repeated non-unit-stride address work or poor spatial reuse in the inner loop.

### Existing route to strictify first

- `LoopNestAnalysis`, affine expressions, SCEV, `LoopAccessAnalysis`, and `DependenceAnalysis`;
- loop simplify, LICM, induction simplification, and `LoopStrengthReduce`;
- LIR address hoisting and Machine scheduling/RA downstream.

Inspect rejection counters before adding a new transform. Common actionable gaps are derived affine expressions hidden behind copies, normalized row-base facts, non-canonical but provable latches, overly coarse alias bases, and pressure gating that ignores actual reuse.

### Advanced candidates

**Loop interchange**

- Benefit hypothesis: put unit-stride/reuse-friendly access in the inner loop, reduce cache/LSU pressure.
- Additional legality: permutation-direction dependence proof for every read/write pair; side effects and exits must be reorderable.
- Profitability: external stride/locality estimate; reject when improved locality is offset by extra address work or poor trip shape.

**Loop tiling/strip mining**

- Benefit hypothesis: retain working sets and reuse in cache, shorten reuse distance.
- Additional legality: dependence-compatible tile schedule, exact boundaries/remainders, overflow-safe bound construction.
- Profitability: target-calibrated working-set model, sufficient trip counts, bounded code/branch overhead.

**Unroll-and-jam**

- Benefit hypothesis: reuse loaded rows/values across outer iterations and reduce loop/control overhead.
- Additional legality: cross-iteration dependence proof and exact remainder handling.
- Profitability: strict unroll/code-size/register-pressure budgets; final RA must not add spills.

**Boundary splitting/loop versioning**

- Benefit hypothesis: isolate a large regular interior from rare boundary checks.
- Additional legality: exhaustive, non-overlapping domains and preserved zero-trip behavior.
- Profitability: interior dominates runtime and duplicated control/code stays bounded.

### Required evidence

- fewer hot address chains, loads, or boundary branches;
- improved stride/reuse signal;
- no extra spill/frame traffic;
- repeated gain on more than one case sharing the IR shape.

Do not enable interchange, tiling, or unroll-and-jam merely because affine analyses exist. Each is a separate admitted patch with separate negative tests.

## Scalar recurrences and address formation

### General recognition

- repeated `base + scaled_iv + invariant_offset` or scalar `iv * constant` work inside a loop;
- one or more recognized induction updates;
- invariant base/stride and safe integer semantics;
- enough dynamic reuse to pay seed/update cost.

### Strictification route

Start with SCEV/LoopAccess-driven `LoopStrengthReduce`, not a second address pass.

Improve in isolation:

- copy-chain and derived-expression recognition;
- neighbor-offset sharing from one cursor;
- row-base recurrence for nested loops;
- runtime-invariant stride recognition;
- precise use count and loop-depth accounting;
- post-rewrite cleanup and pressure checks.

### Proof and cost

- preserve the exact address for every executed iteration;
- preserve zero/one-trip and live-out behavior;
- reject arithmetic overflow in proof construction;
- do not reorder memory operations;
- external model compares removed per-iteration shifts/mul/add/materialization with seed, latch update, added live range, and spills.

Expected final signal: address work falls in the hot loop and frame references do not rise.

## Helper-heavy and call-heavy code

### General recognition

- small internal functions called from a hot loop or many hot sites;
- constant or range-restricted arguments expose branches, division, remainder, or indexing;
- call overhead, argument moves, saves, and missed interprocedural simplification are visible in final assembly.

### Existing route to strictify first

- small/self-recursive inlining, constant-return inlining, pure-call CSE, tail recursion, and function DCE;
- scalar/CFG cleanup immediately after cloning;
- Machine call lowering and RA evidence downstream.

Improve the current inliner using compile-time facts such as caller loop depth, callee size, recursion, constant exposure, and bounded clone growth. Do not embed target benchmark scores.

### Advanced candidates

- bounded constant-argument specialization for internal functions;
- partial inlining of a small hot path with a cold residual call;
- interprocedural readonly/purity summaries for stronger call CSE and motion;
- devirtualization is irrelevant unless the language/runtime later gains indirect calls.

### Proof and cost

- preserve call-by-value, parameter reassignment, recursion, address-taking, and ABI behavior;
- reject unbounded recursive cloning;
- external model weighs saved calls/branches/div-rem against code bytes, I-cache, live ranges, and spill traffic;
- require the downstream fold to appear in final assembly, not only MIR.

## Branch ladders and boolean noise

### General recognition

- repeated compare-to-zero or known `0/1` arithmetic;
- dominated conditions implied by earlier edges;
- long equality chains over one discriminator;
- invariant loop conditions or boundary checks;
- compare/materialize/branch sequences that the backend could fuse.

### Existing route to strictify first

- scalar and boolean canonicalization;
- range facts, SCCP, CFG simplification, boolean-branch simplification;
- if-chain to switch conversion;
- LIR/Machine compare-branch combines and branch emission.

Candidate improvements:

- correlated-value propagation with dominance/path facts;
- conservative jump threading with low duplication;
- branch folding from singleton/excluding ranges;
- compare-to-branch fusion across harmless copies;
- dense switch/layout tuning based on final range/density and target emission.

### Advanced candidates

**Loop unswitching:** only invariant conditions, small bodies, clean exits, bounded duplication, and a strong external branch-frequency benefit.

**If conversion/select formation:** only when the target representation supports an actually cheaper branchless sequence and both arms are safe to execute. Never speculate loads, calls, division by zero, or side effects.

### Evidence

Require fewer hot dynamic branches or a shorter compare-branch chain. A lower block count alone is not a performance result. Watch code duplication, jump tables, long branches, and register pressure.

## Memory redundancy and motion

### General recognition

- repeated loads from the same precise memory key;
- store followed by dominated reload;
- overwritten stores with no intervening observation;
- loop-invariant loads protected from writes/calls;
- redundant store-back of an unchanged value.

### Existing route to strictify first

- `AliasFacts`, MemorySSA-lite, load/store forwarding, DSE;
- invariant-load materialization/LICM where current proof permits;
- repeated-load materialization and redundant store-back cleanup.

Strengthen exact clobber/use queries and rejection taxonomy before attempting motion. Unknown calls, pointer-like aliases, dereferenced locals, symbolic array overlap, and escaping objects remain barriers.

### Advanced candidates

- dominator-scoped load CSE using MemorySSA clobber equality;
- load PRE with edge insertion and memory version proof;
- MemoryPhi-equivalent join versions for precise merges;
- loop load elimination with dependence/alias protection;
- stronger DSE across blocks and loops;
- store-to-load forwarding through exact affine addresses.

### Proof and cost

- same value and memory version on every path;
- no volatile/external observation if such semantics are introduced;
- calls modeled by effects, unknown calls clobber conservatively;
- external model weighs removed hot loads/stores and dependency latency against longer value live ranges and spills.

Do not implement alias-sensitive load PRE in scalar SSA alone; it lacks memory SSA semantics.

## Scalar redundancy, GVN, and PRE

### General recognition

- equivalent pure scalar expressions across dominated blocks;
- redundant computations available on some but not all predecessor paths;
- phi/copy structure prevents current global CSE;
- expressions survive MIR cleanup and remain duplicated in SSA/LIR/assembly.

### Existing route to strictify first

SSA already has dominated global CSE plus SCCP, simplification, CFG cleanup, and DCE. First identify why it misses:

- non-canonical operands;
- value numbering lost across commutative forms/casts;
- dominance scope too narrow;
- phi translation absent;
- cleanup order hides equivalence;
- final Machine lowering rematerializes the expression.

### Advanced candidates

**Fuller scalar GVN:** value numbers for pure ops, casts, comparisons, and safe identities with dominance-aware replacement.

**Scalar PRE:** insert a computation only when availability/anticipatability and critical-edge/phi repair are correct. Keep growth budgets and avoid raising pressure for cheap expressions.

**Reassociation:** only exact integer identities or proven-safe semantics; floating-point reassociation requires an explicit language/flag contract and is otherwise rejected.

### Evidence

Final assembly must remove repeated hot computation or dependency height without introducing copies/spills. Adding GVN/PRE because the names sound “advanced” is not admission evidence.

## Division, remainder, and bit arithmetic

### General recognition

- signed/unsigned division or remainder by constants;
- quotient and remainder both computed from related operands;
- boolean/bit idioms implemented through loops or branch ladders;
- known ranges/known bits expose simpler target instructions.

### Existing route to strictify first

- scalar canonicalization and constant folding;
- range-based non-negative proofs;
- LIR/Machine strength reduction and compare-branch combines.

Candidate improvements:

- broaden constant-divisor lowering beyond powers of two only with exact signed semantics and tested magic-number construction;
- share quotient/remainder derivations when profitable;
- recognize algebraic bit idioms from IR/data-flow facts, not helper names;
- propagate known boolean/range/bit facts through casts and copies;
- remove loop-based idioms only when the mathematical function and all edge cases are proven.

External model gives high priority to hot `div*`/`rem*` removal on BOOM, but must account for longer multiply/shift dependency chains and code size. Negative tests must include zero, negative values, minimum integer, and boundary shifts as applicable.

## Register-pressure and long-expression shapes

### General recognition

- many simultaneously live scalar values;
- repeated materialization and copies;
- call-crossing live ranges;
- frame references or explicit spill/reload trace;
- IR optimization increases live range even while reducing arithmetic.

### Existing route to strictify first

- LIR dead assignment/copy cleanup;
- Machine producer-copy combines and coalescing;
- GreedyRA priorities, allocation matrix, spill/reload rewrite;
- cheap rematerialization and post-RA cleanup where present.

Candidate improvements:

- more precise live intervals/holes and copy affinity;
- rematerialize constants, addresses, and cheap pure derived values;
- pressure-aware scheduling and transform rejection;
- spill-slot reuse only with non-overlapping liveness proof;
- post-RA redundant copy/reload cleanup;
- split long live ranges at profitable, legal boundaries.

The allocator-local spill cost interface remains local to allocation. External cost modeling judges whole-patch frame traffic and runtime. Machine verification and ABI tests are mandatory.

## Machine scheduling and block layout

### Scheduling shapes

- load followed immediately by a dependent use;
- serial address/load/use chains with independent ALU work nearby;
- multiply/divide latency exposed on the critical path;
- excessive live ranges caused by moving producers too early.

Schedule only within proven dependency/memory/call barriers. Use explicit and implicit operands, physical registers, and memory effects. External evidence must show reduced dependency height without extra pressure/spills.

### Layout shapes

- hot fallthrough goes through an unconditional jump;
- unlikely paths interrupt loop body layout;
- branch inversion can improve fallthrough;
- long-branch expansion appears after final label layout.

Advanced candidates include Machine block placement, branch folding, safe inversion, and post-layout long-branch shrinking. Use profile/frequency evidence externally or stable CFG heuristics internally; never case names. Preserve label ranges and scratch-register rules.

## Aggregate/object promotion

### General recognition

- non-escaping local aggregate or array with constant/provable indices;
- repeated stack loads/stores that could become scalars;
- address is not observed or passed to unknown code;
- object size and element count are bounded.

### Candidates

- SROA-like splitting of safe fixed fields/elements;
- mem2reg promotion after splitting;
- scalar replacement across a small loop with exact alias facts;
- initializer/store cleanup exposed by promotion.

### Proof and cost

- prove non-escape and exact accessed regions;
- preserve initialization, aliasing, and call semantics;
- cap promoted element count and SSA/RA pressure;
- require fewer final frame loads/stores without spill replacement.

## Advanced optimization readiness

| Optimization | Required foundation before implementation | Current stance |
| --- | --- | --- |
| scalar GVN strictification | canonical expressions, dominance, SSA verifier | inspect existing global CSE first |
| scalar PRE | availability/anticipatability, phi translation, edge insertion, growth/pressure guard | separate admitted pass |
| memory PRE | precise MemorySSA clobbers/joins plus alias/call effects | analysis first |
| loop interchange | normalized nests/accesses and direction-aware dependence proof | disabled until proven |
| tiling | interchange-grade dependence, domain/boundary construction, cache model | disabled until proven |
| unroll-and-jam | trip/remainder proof, cross-iteration dependence, pressure model | disabled until proven |
| polyhedral scheduling | complete affine domain/access model and conservative fallback | optional future substrate |
| RVV vectorization | legality, VPlan-like representation, ABI/target/contest permission | emission remains disabled |
| learned global profitability | stable external dataset and target calibration | external only |

Analysis-only work must be performance-neutral and tested for conservative rejection. Do not enable the consuming transform in the same patch merely to manufacture a runtime win.

## Pass strictification checklist

Before adding a new pass, answer all of these for the existing route:

- [ ] Does it already see the candidate?
- [ ] Which exact rejection counter fires?
- [ ] Is candidate discovery missing a canonical form or shared analysis fact?
- [ ] Is legality too coarse, and can it be made strictly more precise without optimism?
- [ ] Does the rewrite work on a nearby positive case?
- [ ] Does a cleanup-order issue hide the final result?
- [ ] Does lowering, scheduling, or RA erase the IR win?
- [ ] Is a local growth/pressure threshold blocking a genuinely profitable case?
- [ ] Can the threshold change be justified by a general feature and a negative test?
- [ ] Will strictification improve more than one sample with the same IR shape?

If the answer identifies a bounded gap, patch the existing route. Add a new pass only when the missed optimization has a distinct invariant, mutation contract, and pipeline position.
