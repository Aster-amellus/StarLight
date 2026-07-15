# Optimization Pipeline

StarLight uses LLVM-style optimization concepts while keeping a self-contained
implementation. Public names should describe compiler concepts and invariants,
not implementation maturity.

## Naming

Public pass IDs, stats keys, documentation headings, and new debug filters use
canonical names such as `licm`, `loop-reduce`, `indvars`, `scalar-evolution`,
`loop-accesses`, `memoryssa`, `dse`, `machine-scheduler`, and
`machine-block-placement`.

Do not add public names that describe an incomplete implementation. If a pass
covers only part of the general optimization, encode the supported invariant in
the verifier, rejection counters, tests, and comments. Keep legacy aliases only
for compatibility with existing scripts.

## Phase Order

The MIR `-O1` route is intentionally phase-structured:

1. Canonicalization prelude.
2. IPO cleanup.
3. Scalar cleanup.
4. Aggregate and repeated-region cleanup (`LoopRepeatOverwriteElim`, bounded SROA).
5. Memory cleanup.
6. Loop optimizer.
7. Late cleanup.

The aggressive multi-loop route extends this foundation in this order:

1. `LoopNestAnalysis`.
2. `ScalarEvolution`.
3. `LoopAccessAnalysis`.
4. `DependenceAnalysis`.
5. `LoopStrengthReduce` driven by affine access facts and hot-loop counters.
6. Dependence-gated `LoopInterchange`, `LoopTiling`, and `LoopUnrollAndJam`.
7. Machine optimization: `MachineCombiner`, `GreedyRegisterAllocator`,
   `MachineScheduler`, `MachineBlockPlacement`, `BranchFolder`, and
   `PeepholeOptimizer`.

Presburger-backed dependence checks and a polyhedral scheduler are optional
extensions behind the same `LoopAccessAnalysis` and `DependenceAnalysis`
interfaces. They must reject when the affine model is incomplete. RVV support is
reserved behind VPlan-like loop metadata and must keep RVV emission disabled
until the contest rules for the active stage allow it.

## Contest Compliance

Optimizations must not match benchmark names, file names, helper function names,
or source text patterns. Idiom recognition is allowed only when range,
scalar-evolution, known-bits, alias, and dependence facts prove the mathematical
invariant. Missing proof is a legality rejection, not an opportunity for a
best-effort rewrite.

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
