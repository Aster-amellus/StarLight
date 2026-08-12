# Optimization Pipeline

StarLight uses LLVM-style optimization concepts while keeping a self-contained
implementation. Public names should describe compiler concepts and invariants,
not implementation maturity.

## Naming

Public pass IDs, stats keys, documentation headings, and new debug filters use
canonical names such as `licm`, `loop-reduce`, `scalar-evolution`,
`loop-accesses`, `memoryssa`, `dse`, `machine-scheduler`, and
`machine-block-placement`.

Do not add public names that describe an incomplete implementation. If a pass
covers only part of the general optimization, encode the supported invariant in
the verifier, rejection counters, tests, and comments. Keep legacy aliases only
for compatibility with existing scripts.

## Phase Order

The MIR `-O1` route is intentionally phase-structured:

1. Canonicalization prelude and IPO cleanup.
2. A bounded scalar-cleanup fixed point.
3. Repeated-region recognition and one memory-cleanup group.
4. Loop simplification, global-value hoisting, LICM, and tail-exit cleanup.
5. Stencil versioning and the branch/jam transforms. Expensive memory cleanup
   is repeated only when stencil versioning changed MIR.
6. `LoopStrengthReduce`, then `SimpleLoopUnroll`, carried-store forwarding, and
   loop pure-call CSE. Strength reduction runs before factor unrolling so SCEV
   consumes the canonical single-step induction instead of a duplicated update
   chain.
7. Post-loop scalar/global transforms and one late load-CSE/materialization
   group.

There is no whole-loop-pipeline fixed point. Structural transforms request
focused scalar cleanup and loop simplification only when their outcome reports
a relevant change. Local CSE runs once after the scalar fixed point because
cycling it with copy propagation would repeatedly create and remove the same
reuse copy.

The production loop-analysis path uses `LoopNestAnalysis`, `ScalarEvolution`,
exact use-point `AffineResolver` results, alias/range facts, and bounded pressure models. Machine
optimization then applies target combines, greedy register allocation, the
local load-use scheduler, typed post-schedule physical combines, frame-operand
finalization, and block-aware fallthrough emission. Text assembly cleanup is
limited to final-distance long-branch relaxation.

The former Presburger-backed dependence checks and polyhedral scheduler are
preserved on `experiment/polyhedral-8aa3a3e`; they are not part of the production
pipeline because their benchmark return did not justify their code and compile
time cost. RVV support is reserved behind VPlan-like loop metadata and must keep
RVV emission disabled until the contest rules for the active stage allow it.

## Contest Compliance

Optimizations must not match benchmark names, file names, helper function names,
or source text patterns. Idiom recognition is allowed only when range,
scalar-evolution, known-bits, alias, and dependence facts prove the mathematical
invariant. Missing proof is a legality rejection, not an opportunity for a
best-effort rewrite.

The canonical O1 legality domain is Move-free MIR. Frontend lowering emits
`Copy` for SysY values, and `run_o1_passes_with_debug` rejects any `Move`
operand before the first pass mutates the program. Individual pass tests may
still construct `Move` to verify a pass-local conservative path, but no
production O1 transform may rely on treating consumption as reusable data.

This applies equally to bitfold idioms, helper functions such as hand-written
bitwise operators, matrix kernels, transposes, convolution boundaries, and any
future vectorization path.

## Performance Gate

Before changing optimization behavior, produce an Optimization Admission Report:

1. Target metric.
2. Baseline command and result.
3. Hot-path evidence.
4. Cost model.
5. Expected upper bound.
6. Correctness risks.
7. Benchmark protocol.
8. Abort condition.

Use `Test_Cases/performance` for performance claims. Functional suites prove
correctness, but performance improvements must be visible in performance cases,
static assembly mix, pass stats, or the target runner. Static instruction count
alone is not enough; the cost model must mention the hot cost being reduced:
address arithmetic, loads, stores, calls, branches, division/remainder,
spill/reload traffic, or dependency height.

## Comments

Every non-obvious performance optimization needs a `// PERF:` comment at the
rewrite boundary. The comment should state the cost model and the proof gate.
If legality depends on alias, affine, range, dependence, or target constraints,
the nearby code should document the invariant being relied on.

Do not add comments that merely restate code mechanics. Prefer comments that
make a future reviewer able to reject unsafe extensions.

## Commit Rules

Use separate commits for:

- Naming and metadata refactors.
- Analysis additions.
- Behavior-preserving migration to new analyses.
- Behavior-changing optimizations.
- Documentation updates when they are not part of a code invariant.

Every behavior-changing optimization commit must state the hot-path evidence,
equivalence invariant, validation commands, and remaining risk in the commit
body. Conservative analysis-only commits should still include focused tests and
pass-stat evidence when they affect the optimization route.
