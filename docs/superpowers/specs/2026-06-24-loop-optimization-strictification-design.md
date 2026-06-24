# Loop Optimization Strictification Design

## Purpose

The next optimization stage targets the performance-folder multi-loop geometric mean first. The current compiler already has the required foundation pieces: `LoopNest`, affine expressions, `ScalarEvolution`, `LoopAccessAnalysis`, conservative dependence gates, and an LLVM-style route document. The missing step is to make the hottest real optimization path consume those facts in a stricter, more explainable way.

This design covers two routes:

- Route A: make `LoopStrengthReduce` consume shared `ScalarEvolution` and `LoopAccessAnalysis` facts so repeated loop-body address arithmetic can become preheader setup plus latch recurrences.
- Route C: strengthen `DependenceAnalysis` into a proof-carrying, conservative analysis substrate for subsequent loop transforms.

The design does not enable loop interchange, tiling, strip mining, RVV, bitfold recognition, or benchmark-specific transforms. Those require separate admission reports and separate implementation plans.

## Success Criteria

The implementation is successful only if it satisfies all of these conditions:

- Functional and h-functional tests keep passing.
- `Test_Cases/performance` still completes.
- The primary reported metric is the geometric mean over multi-loop performance cases: `01_mm*`, `matmul*`, `many_mat_cal-*`, `conv2d-*`, and `transpose*`.
- Route A changes are visible at the RV64GC assembly level through fewer repeated address-materialization operations or through explicit rejection stats explaining why a candidate did not fire.
- Route C returns stronger proof information without enabling memory reordering in this stage.
- Every non-obvious performance rewrite has a `// PERF:` comment that states the cost model and the legality facts.
- No source-name, function-name, benchmark-name, or sample-shape trigger is introduced.

## Design Constraints

The implementation must preserve the existing contest compiler shape:

- The public CLI remains `compiler <input> -S -o <output> [-O1]` plus existing diagnostic flags.
- MIR O1 stays the optimization surface for Route A and Route C.
- The old removed backends and alternate pipelines stay removed.
- No third-party crates or workspace reshaping are introduced.
- Rust remains compatible with the repository MSRV.

The analysis model must be conservative:

- Unknown affine expressions reject optimization.
- Detected arithmetic overflow rejects optimization.
- Unknown memory bases or possible symbolic write overlap reject dependence independence.
- Divisibility in a GCD dependence test means "may intersect", not "safe".
- Profitability rejection is acceptable; incorrect acceptance is not.

## Architecture

The design introduces a shared normalized loop-address fact layer between existing analyses and transforms.

`ScalarEvolution` remains responsible for scalar affine facts. It recognizes loop IVs and derived affine expressions such as `i * stride + j + constant` when they are built from side-effect-free integer scalar definitions. It does not reason about memory order.

`LoopAccessAnalysis` remains responsible for collecting memory accesses in loops. It will attach a normalized address expression to accesses when it can prove one from the current `Place::Index` and SCEV facts. It also records stable program order so diagnostics and dependence checks are deterministic.

`LoopStrengthReduce` consumes those access facts. It still keeps the existing loop-shape gates: innermost loop requirement, preheader, supported latch, no calls, no reentry, and known induction. The new path expands candidate discovery from normalized access expressions, then uses explicit legality and profitability gates before using the existing rewrite machinery.

`DependenceAnalysis` becomes proof-carrying. It returns either an independent proof or a conservative rejection. The first new mathematical proof is integer-affine GCD no-intersection. This is one-sided: it can prove two offsets cannot be equal; it never proves ordering or permits loop transformation by itself.

## Components

### Normalized Loop Address

Add a focused analysis type under `src/mir/analysis/loop_address.rs`.

The type represents:

- memory base when known;
- MIR base place;
- affine element offset;
- element size;
- single-IV stride extraction for address recurrences.

This type exists so `LoopAccessAnalysis`, `LoopStrengthReduce`, and `DependenceAnalysis` use one address interpretation instead of three local interpretations. It is a shared invariant-carrying data model, not an alternate optimization pipeline.

### ScalarEvolution Derived Affine Queries

Extend `ScevAnalysis` with derived affine queries for simple scalar locals.

Allowed expression sources:

- integer constants;
- known affine locals;
- addition and subtraction of known affine expressions;
- multiplication by an integer constant;
- single-definition scalar temporaries with no side effects.

Rejected expression sources:

- loads, stores, calls;
- comparisons;
- floats;
- division, remainder, and shifts;
- casts without an encoded value-domain guarantee;
- any expression whose affine arithmetic reports overflow.

The derived expression builder uses a bounded fixed point so compile time remains predictable.

### LoopAccess Integration

`LoopAccess` keeps its existing fields for compatibility and gains:

- stable access order;
- optional normalized loop address.

The analysis only fills the normalized address when all required facts are known. Existing callers remain conservative when the optional address is absent.

### LoopStrengthReduce Admission

`LoopStrengthReduce` gains a route that derives address candidates from `LoopAccessAnalysis`.

Candidate admission order:

1. Match loop header.
2. Require normalized address.
3. Reject overflowed affine offsets.
4. Require a single varying IV term for the access-derived recurrence path.
5. Require the IV to match the loop's supported induction model.
6. Keep existing loop-shape gates.
7. Estimate profitability from dynamic saved address operations versus setup and latch costs.
8. Rewrite only through the existing recurrence machinery.

New stats must explain both success and rejection. Existing stats remain stable.

### Dependence Proofs

`DependenceAnalysis` returns proof-carrying decisions:

- read/read independence;
- distinct precise bases;
- distinct constant offsets;
- GCD no-intersection for compatible bases and element sizes.

It returns conservative rejections for:

- different loops when the query requires same-loop reasoning;
- unknown base;
- unknown offset;
- overflowed offset;
- same constant offset with a write;
- symbolic write overlap;
- GCD may-intersect.

The GCD proof is valid when the difference of two integer-affine offsets has coefficient gcd `g`, and the constant delta is not divisible by `g`. In that case the equation has no integer solution, so the two offsets cannot name the same element. If the test is inconclusive, the result is a rejection.

## Data Flow

The intended flow is:

```text
MIR function
  -> CfgInfo / DominatorTree / LoopInfo
  -> ScalarEvolution
  -> LoopAccessAnalysis with normalized addresses
  -> LoopStrengthReduce candidate admission
  -> MIR rewrite
  -> existing MIR cleanup
  -> LIR
  -> RV64GC assembly
```

Route C uses the same access facts:

```text
LoopAccess pair
  -> base compatibility
  -> offset availability
  -> overflow rejection
  -> constant or GCD proof
  -> proof-carrying independent result or conservative rejection
```

## Error Handling And Rejection Policy

This work does not add broad fallback behavior. Each rejection is an intentional part of the legality model and should be visible through tests or pass stats.

Allowed rejection outcomes:

- no normalized address;
- multi-IV expression for Route A;
- missing induction;
- unsupported latch;
- loop contains calls;
- profitability below threshold;
- unknown or may-overlap dependence.

Rejected candidates must leave the original MIR unchanged.

## Commenting Policy

Comments are required where they encode an invariant or cost model:

- `// PERF:` at non-obvious optimization decisions and rewrite sites.
- Analysis comments explaining one-sided mathematical proofs, especially the GCD test.
- Short comments on fixed-point bounds and why rejected expression kinds are outside the current proof model.

Comments should not restate obvious Rust mechanics. They should explain what makes the optimization legal, profitable, or intentionally conservative.

## Testing Strategy

Unit tests:

- affine helper behavior;
- normalized loop-address single-IV extraction;
- loop-access address attachment and stable order;
- derived SCEV affine local recognition;
- dependence proof taxonomy;
- GCD no-intersection acceptance and may-intersect rejection.

Pass tests:

- `LoopStrengthReduce` reports loop-access candidate stats;
- existing LLVM-style pass-name tests keep passing;
- existing dependence and loop-access tests remain valid.

Integration validation:

- `cargo fmt --check`;
- `cargo test`;
- functional Docker suite;
- h-functional Docker suite;
- performance Docker suite;
- representative assembly/stat generation for `01_mm2`, `many_mat_cal-2`, `conv2d-1`, and `transpose2`.

Performance validation:

- report full O2 and O3 geometric means;
- report multi-loop O2 and O3 geometric means;
- compare pass stats before and after;
- compare representative assembly instruction mix for address-materialization operations.

## Subagent Execution Model

Execution should use subagent-driven development after this design is approved.

Recommended split:

- Baseline agent: collect benchmark, stats, and assembly evidence without source changes.
- Analysis agent: implement normalized loop address facts and SCEV derived affine queries.
- LSR agent: wire LoopAccess facts into `LoopStrengthReduce`, add legality/profitability gates, and validate asm evidence.
- Dependence agent: add proof-carrying decisions and GCD no-intersection tests.
- Documentation/review agent: update docs and check naming, comments, and contest-compliance constraints.

The main agent remains responsible for sequencing, resolving overlapping edits, running final validation, and committing intentionally.

## Non-Goals

This design deliberately does not implement:

- loop interchange;
- tiling;
- boundary split;
- vector code generation;
- source-level bitfold recognition;
- benchmark-specific fast paths;
- new parser or HIR language features;
- new backends or alternate pipelines.

Those optimizations depend on stronger legality and profitability evidence than this stage currently admits.

## Review Checklist

The implementation is ready for review when:

- Route A candidates come from shared analysis facts rather than local ad hoc reconstruction alone.
- Route A rewrites have `// PERF:` comments at the admission or rewrite point.
- Route C proof results are explicit and conservative.
- Unknowns and overflows reject optimization.
- No names or file paths from performance cases are used as optimization triggers.
- The final report includes changed files, validation commands, benchmark/geomean evidence, assembly evidence, remaining risk, and git status.
