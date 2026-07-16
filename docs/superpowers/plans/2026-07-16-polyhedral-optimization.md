# Exact Polyhedral Optimization Execution Plan

## Goal and Scope

Build a self-contained affine loop optimizer for StarLight that can prove
integer iteration domains, memory dependences, schedule legality, and code
generation without benchmark-name matching or third-party solver libraries.
The implementation targets RV64GC and BOOM v3. It must preserve the existing
contest CLI and reject any region whose integer, alias, control-flow, or i32
overflow semantics cannot be proved.

This work deliberately separates three concerns:

- exact arithmetic and Presburger solving bound compiler work and prove
  legality;
- schedule search describes legal loop orders and transformations;
- profitability remains an external assembly/benchmark decision. Solver
  budgets are not a target cost model.

## PPoly-0 Optimization Admission Report

### Target metric

The final metric is BOOM v3 execution time. Until BOOM access is available,
final RV64GC assembly shape is the acceptance evidence and QEMU timing is only
an iteration signal. Compile time may rise by at most 1.5x on the frozen
three-sample set for a default-enabled transformation.

### Frozen baseline

The initial baseline was built from commit
`30521a230b773bf87996b499018f18fe8449796a` plus the independently reviewed
`LoopBitwiseDigitReduction` working-tree change. The release compiler SHA-256
was `fedae8cfb1c5957890e7687788ee2914bfde5efbbe48de077a4a226d13d56ad8`.
Every sample passed the MIR and complete-pipeline verifiers.

| Sample | Instructions | Loads | Stores | Conditional branches | Jumps | Mul | Div/rem |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_mm2` | 174 | 12 | 11 | 26 | 15 | 2 | 0 |
| `matmul2` | 255 | 22 | 10 | 21 | 22 | 15 | 0 |
| `transpose2` | 83 | 7 | 7 | 9 | 6 | 3 | 1 |
| `many_mat_cal-2` | 225 | 16 | 13 | 29 | 13 | 6 | 0 |

All four final hot bodies are currently spill-free. A transformation that adds
hot-loop frame loads or stores is therefore a pressure regression unless a
larger measured gain outweighs it.

### Hot-path evidence

- `01_mm2` already strength-reduces six address candidates, but ten nests are
  rejected by branch-jam and unroll-and-jam control gates. Its hot update is
  two loads, one multiply, one add, and one store with two `+4` cursors.
- `matmul2` has one branch-reduction jam rewrite and sixteen address rewrites,
  but its main kernel retains memory-dependent control and mixed `+4`/`+1200`
  streams. A polyhedral detector must reject that non-affine branch until a
  separate versioning proof exists.
- `transpose2` has a triangular domain and reads/writes the same object, but its
  addresses also contain the bilinear products `i * rowsize` and
  `j * colsize`. The first constant-stride SCoP detector must therefore report
  `NonAffineAccess`; it is not valid evidence for an interchange dependence
  proof. The dependence-negative fixture is instead a constant-stride nest
  whose write reads `a[i - 1][j + 1]`, so the unsafe direction is represented
  exactly without runtime-stride assumptions.
- `many_mat_cal-2` already has factor-two unroll-and-jam. Its matrix kernel is a
  transfer/no-regression sample and a later tiling candidate.

### Expected upper bound

Historical Clang/Polly-enabled results nominate matrix and transpose families,
but combine many optimizations and an older StarLight baseline; they are not a
causal performance claim. Analysis-only phases have an expected runtime gain of
zero. Each behavior-changing consumer must establish its own assembly upper
bound before implementation.

### Correctness risks

- integer versus rational feasibility, especially divisibility and non-unit
  loop steps;
- i32 wrap and SysY truncating division semantics;
- existential-variable capture during set operations;
- statement-order, RAW, WAR, and WAW dependences;
- pointer parameters, calls, raw stores, and unknown clobbers;
- zero-trip/remainder behavior when regenerating loops;
- register-pressure and code-size growth after tiling or schedule expansion.

### Benchmark protocol

Every behavior-changing transformation freezes exactly three samples:

1. a positive shape that isolates the intended dynamic cost;
2. a legality-negative shape with a nearby but unsafe dependence/control case;
3. a pressure or transfer case that catches spill, code-size, and compile-time
   regressions.

Run the owning unit tests and one targeted MIR/assembly verifier first. Compare
final assembly only for the three frozen samples. Run targeted QEMU only when
assembly changes in the intended hot region. Run the full functional suites
after the mechanism is stable, not during every iteration.

### Abort conditions

Stop the active mechanism when any of the following occurs:

- legality needs a rational relaxation, alias guess, source-name fact, or a
  dropped congruence;
- solver exhaustion is treated as anything other than `Unknown` and rejection;
- final assembly does not change in the intended hot region;
- a spill/frame regression erases the expected hot-cost reduction;
- compile time exceeds the admitted 1.5x ceiling;
- the positive sample's expected improvement falls within measurement noise.

## Architecture and Execution Order

### PPoly-1: exact arithmetic

- `ExactInt`: allocation-free `i128` fast path plus bounded sign-magnitude
  arbitrary precision fallback;
- `ExactRational`: canonical positive denominator, cross-cancellation, and
  comparison without unbounded cross products;
- deterministic limb-work and magnitude limits;
- no connection to the default optimization pipeline.

### PPoly-2: Presburger core

- typed domain/range/symbol/local dimensions with explicit semantic space
  identity;
- exact affine expressions, equality, inequality, congruence, finite DNF sets,
  and maps;
- alpha-renaming of existential locals during boolean operations;
- bounded Cooper elimination with exact divisibility preservation;
- three-valued `Empty`, `NonEmpty`, or `Unknown(limit)` results;
- small-domain differential tests against exhaustive enumeration.

Only `Empty` may prove that a dependence does not exist.

### PPoly-3: SCoP detection

- run after loop canonicalization and stencil legality work but before
  `LoopStrengthReduce`, while multidimensional `Place::Index` structure still
  exists;
- derive affine values from ordered, dominating definitions rather than
  treating arbitrary locals as symbols;
- represent statement instances, integer domains, original schedules, scalar
  dependences, and ordered array access maps;
- reject calls, raw pointer stores, unknown bases, irreducible/multi-latch
  loops, unsupported internal control, and possible i32 wrap.

### PPoly-4: exact dependence relations

- build RAW, WAR, and WAW relations between source and sink instances;
- include source-before-sink execution order for same-iteration statements;
- project equality of exact access maps through both statement domains;
- derive direction/distance information only from exact set queries;
- keep read/read pairs and proven-distinct objects out of the solver.

### PPoly-5: schedule tree and identity proof

- represent domain, sequence, band, filter, and mark nodes;
- construct the original identity schedule and round-trip every statement's
  exact iteration/static coordinates;
- prove identity and candidate schedules against the complete dependence set;
- keep generic schedule-to-MIR regeneration out of scope until a candidate
  needs it. The implemented consumers rewrite the smallest existing CFG
  control bundle and preserve zero-trip, scalar live-out, and exit-edge
  behavior directly.

### PPoly-6: strict rectangular interchange

- require one perfect, rectangular, two-loop SCoP with no iterator live-out;
- build the `[1, 0]` permutation, prove every RAW/WAR/WAW dependence legal,
  and reject any `Unknown` result;
- apply only when the exact affine access order materially improves byte
  locality;
- swap the already-proved start, guard, and update bundles rather than
  synthesizing a new loop nest.

### PPoly-7: adjacent producer/consumer fusion

- require adjacent, equal-domain, two-dimensional perfect SCoPs and an
  effect-free connector;
- enumerate complete cross-region conflicts and accept direct fusion only
  when the fused schedule is exact and legal;
- remap the right iterators into the retained left nest, then run generic load
  forwarding and dead-store elimination while equal `Place::Index` structure
  is still available;
- extend exact dynamic-place alias equality only as a cleanup fact. It does
  not allow memory motion when an address or clobber remains unknown.

### PPoly-8: factor-four unroll-and-jam integration

- group four provably adjacent affine output lanes in the existing
  unroll-and-jam pass;
- execute a factor-two cleanup and then the original scalar cleanup, covering
  every trip count without duplicating or skipping an iteration;
- require exact dependence, row stride greater than three, and projected MIR
  integer pressure at most 20 (`original + 7` new live values);
- treat this as one strict schedule consumer, not as general rectangular
  tiling or a source/case specialization.

### PPoly-11: bounded-extent runtime-versioned fusion

- handle dynamic rectangular row-major `rows x cols` domains with one proven
  inner-extent guard, while preserving the original nests as the slow path;
- require corresponding left/right outer controls to match and corresponding
  inner controls to match. Both loops must be zero-based unit-step, but the
  stable outer bound `rows` need not equal the stable inner bound `cols`;
- require every potentially conflicting cross-phase access to have the same
  affine address map. For `address = c + inner * (radix * i + j)`, guard only
  `cols <= radix`: the row count does not affect injectivity, and address
  equality then implies equal `i` and `j`;
- enter this independent proof only after `DependenceUnknown` or
  `LegalityUnknown`. A proved `IllegalSchedule`, resource/analysis contract
  error, or any other result remains a hard rejection;
- require the proven radix/maximum legal column extent to be at least four and
  cap versioning at eight cloned blocks and 64 statements. These are local
  code-growth guards, not a global cost model.

Other consumers remain independent admission decisions. Specialized stencil,
branch-reduction, and address passes stay as fallbacks whenever an exact
polyhedral proof or local profitability gate rejects a region.

## Current Execution Ledger

- [x] Freeze PPoly-0 compiler identity, MIR/ASM, pass stats, and static mix.
- [x] Isolate and commit the pre-existing fixed-width digit-reduction work.
- [x] Implement and test bounded exact integer/rational arithmetic.
- [x] Close Presburger space-identity, local alpha-renaming, and build-budget
  invariants found by adversarial review.
- [x] Complete bounded Cooper projection and differential testing; only
  `Empty` is consumed as a proof and every resource limit returns `Unknown`.
- [x] Land ordered affine-value resolution with transitive per-operation i32
  no-wrap obligations.
- [x] Prove no-wrap against point-specific reach domains, including rejected
  solver exhaustion, intermediate overflow, and temporal self-justification.
- [x] Implement bounded SCoP detection, analysis counters, and strict
  call/control/alias/overflow rejection.
- [x] Implement complete exact RAW/WAR/WAW dependence relations and preserve
  original same-iteration statement order.
- [x] Build and verify identity schedule trees and exact permutation legality.
- [x] Enable strict two-loop rectangular interchange in the real MIR O1 loop
  pipeline.
- [x] Enable direct adjacent SCoP fusion followed immediately by exact generic
  load forwarding and dead-store cleanup.
- [x] Integrate factor-four unroll-and-jam with factor-two and scalar cleanup,
  exact dependence checks, and a register-pressure gate.
- [x] Enable bounded-extent runtime-versioned row-major fusion with one outer
  guard and a preserved slow path.
- [x] Recheck the PPoly-0 compile-time ceiling with the release compiler:
  default-enabled polyhedral fusion/interchange is 1.1843x the same compiler
  with both consumers disabled, below the admitted 1.5x ceiling.
- [x] Complete the final broad functional gate once after mechanism freeze:
  `Test_Cases/functional` passed 100/100 and `Test_Cases/h_functional`
  passed 40/40; `39_fp_params` is included in the latter result.
- [ ] Run repeated BOOM v3 measurements. QEMU results below are iteration
  signals and do not establish the target performance claim.

## Schedule Candidate Admission Ledger

| Candidate | State | Legality and local guard | Final-assembly / target evidence | Decision |
|---|---|---|---|---|
| Identity schedule | Implemented analysis substrate | Exact statement coordinates plus complete dependence legality; any solver limit is `Unknown` | Analysis-only, so expected runtime gain is zero | Keep as the reference schedule; no performance claim |
| Two-loop interchange | Implemented and default-enabled | Perfect rectangular SCoP, no IV live-out, complete exact dependences, exact locality improvement | Rewrite and MIR verifier tests are present; no isolated BOOM result is recorded here | Keep the strict consumer; do not generalize its legality from locality |
| Direct two-loop fusion + memory cleanup | Implemented and default-enabled | Equal domains, adjacent pure connector, complete cross-region conflict proof, no scalar/live-out conflict | Final MIR removes the proved producer-store/consumer-load round trip | Keep; unsupported or illegal schedules reject without versioning |
| Factor-four unroll-and-jam (PPoly-8) | Implemented and default-enabled | Exact adjacent-lane dependence, stride `> 3`, trip-count cleanup proof, pressure `original + 7 <= 20` | Large QEMU iteration signal and no hot spill; measured footprint cost is recorded below | Keep |
| Bounded row-major fusion versioning (PPoly-11) | Implemented and default-enabled | Matching left/right rectangular `rows x cols` controls, zero-based unit-step loops, identical conflict maps, proven `cols <= radix`, radix at least four, clone cap `8` blocks / `64` statements; fallback is limited to `DependenceUnknown` / `LegalityUnknown` | Fast-path ASM deletes the intermediate memory phase; QEMU delta is within noise | Keep for the proved ASM mechanism; runtime claim waits for BOOM |
| General rectangular strip-mining / tiling | **Not admitted or implemented** | Missing a general bound/remainder regenerator and a pressure-safe tile-shape proof | No frozen case yet demonstrates an above-noise final-ASM upper bound after RA | Stop before code until one hot affine case, three frozen shapes, and a spill/code-size budget pass admission |
| Skewing / wavefront schedules | **Not admitted or implemented** | Missing an exact code generator for transformed bounds and a sample whose carried dependences require a legal skew | No measured BOOM or QEMU upper bound | Stop until a real hot carried-dependence shape and exact transformed-domain proof exist |
| Runtime pointer-alias versioning | **Not admitted or implemented** | Pointer extent, overlap range, escape/call clobbers, and slow-path CFG preservation are not yet proved | No evidence that pointer overlap is the sole blocker on a hot sample | Stop rather than infer non-aliasing from source names or parameters |
| Broader schedule search | **Not admitted or implemented** | Current production candidates are identity, one interchange permutation, and strict fusion; arbitrary candidate generation/codegen is absent | No externally ranked candidate set or target calibration exists | Stop until legal candidate enumeration, bounded codegen, and external ASM ranking are specified |

The PPoly-8 grouping does not satisfy the general-tiling row above: it has a
fixed factor, one proven reduction shape, and existing scalar remainder code.
Likewise, PPoly-11 versions one exact row-major injectivity condition; it is not
general pointer alias versioning. Distribution and fusion outside the strict
adjacent two-dimensional form also remain unimplemented.

## Measured Implementation Evidence

### PPoly-8: factor-four unroll-and-jam

The frozen positive shape was `many_mat_cal-2` at `T = 411`, comparing the old
factor-two loop with the factor-four main loop plus pair/scalar cleanup.

| Metric | Factor two | Factor four | Delta |
|---|---:|---:|---:|
| QEMU median elapsed | 105.774 ms | 78.015 ms | **-26.24% elapsed**, +35.58% throughput |
| Linked `size` text field | 4,777 B | 4,973 B | +196 B (+4.10%) |
| ELF `.text` section | 3,272 B | 3,468 B | +196 B (+5.99%) |
| Hot-loop frame traffic | none | none | no spill/reload regression |
| Function frame | 64 B | 64 B | unchanged |

For this fixed trip count the lane grouping analytically removes 17,229,942
common-input load executions relative to factor two and approximately 86.15
million load/control/update executions in total. The final ASM contains four
lane accumulators, a factor-two cleanup, and a scalar cleanup; it contains no
hot `sp` load/store. The code-size increase is an explicit offsetting cost, but
the QEMU signal is much larger than it and the mechanism is retained. BOOM v3
still determines the final target benefit.

### PPoly-11: bounded-extent runtime-versioned fusion

The frozen positive shape was the square `many_mat_cal-2` instance, where
`cols = n` is guarded by `n <= 1024`; the slow path retains both original
nests. At the benchmark input `T = 411`, the fused fast path removes exactly
168,921 intermediate `C` loads and 168,921 intermediate `C` stores: 1,351,368
bytes of dynamic memory traffic,
plus the second `O(T^2)` loop's control and address recurrence. The hot fast
body remains spill-free and the frame remains 64 B.

| Metric | PPoly-8 baseline | Versioned fusion | Delta |
|---|---:|---:|---:|
| Five-run interleaved QEMU median | 75.474 ms | 75.243 ms | -0.306% elapsed; within run-to-run spread |
| Observed run range | 74.788-77.354 ms | 73.955-75.706 ms | overlapping; neutral signal |
| Linked `size` text field | 4,973 B | 5,125 B | +152 B (+3.06%) |
| ELF `.text` section | 3,468 B | 3,620 B | +152 B (+4.38%) |
| Hot-loop frame traffic | none | none | no spill/reload regression |

An ephemeral minimum-boundary probe (not a repository fixture) using
`A/B/C[100][4]` recorded `versioned_rewrites=1` and the final-ASM guard
`li 4; blt 4, cols, slow`. On QEMU, O0 and O1 both produced `2` for
`rows=2, cols=4`; both produced `0` for `rows=0, cols=5`, exercising the
zero-iteration, guard-false slow path. The O0/O1 output SHA-256 hashes matched
pairwise for both inputs.

All ten interleaved runs produced `770269408`. Final ASM contains one outer
guard, a fast body with two input loads and one final `C` store, and the
unchanged slow nests; the intermediate `C` store/load pair is absent only from
the proved fast path. This is accepted as an exact, general shape-driven ASM
improvement, not reported as a QEMU speedup. The whole-program QEMU effect is
expected to be small because the deleted phase is `O(T^2)` while the later
matrix kernel is `O(T^3)`.

### Compile-time admission gate

The release compiler was measured on the frozen three-case set
`many_mat_cal-2`, `matmul2`, and `transpose2`. Default compilation and the same
compiler with both `STARLIGHT_DISABLE_POLYHEDRAL_FUSION=1` and
`STARLIGHT_DISABLE_POLYHEDRAL_INTERCHANGE=1` were interleaved for seven rounds.
The first round was discarded as warmup; each remaining observation is the
sum of the three case compile times.

| Configuration | Median of six three-case totals | Ratio |
|---|---:|---:|
| Fusion + interchange disabled | 50.113 ms | 1.0000x |
| Default pipeline | 59.347 ms | **1.1843x** |

The measured compile-time cost is +18.43%, leaving substantial margin below
the 1.5x admission ceiling.

## Remaining Validation and Stop Conditions

- BOOM v3 repetitions are still required before claiming that either
  transformation improves the contest target.
- The compile-time gate currently passes at 1.1843x. Any later change that
  raises the same frozen protocol above 1.5x aborts or requires reducing exact
  analysis work before integration.
- Broad functional validation passed 100/100 plus 40/40 as the final
  integration gate; it is correctness evidence, not evidence that an
  unmeasured schedule is profitable.
- A new schedule family starts with a separate eight-field admission report
  and exactly three frozen shapes. It does not inherit legality or
  profitability from interchange, fusion, or factor-four grouping.
- Stop immediately on `Unknown` legality, an unmeasured hot spill/reload,
  effectful connector/exit, pointer-overlap uncertainty, unchanged final ASM,
  or an optimistic whole-program upper bound below the frozen noise floor.
