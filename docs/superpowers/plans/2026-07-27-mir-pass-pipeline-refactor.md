# MIR Pass Pipeline Refactor

Date: 2026-07-27

## Objective

Replace the current whole-pipeline repetition with an explicit phase schedule,
precise invalidation, and bounded local fixed points. Preserve general
correctness, reduce MIR optimization complexity and compile-time work, and keep
BOOM v3 performance within the agreed regression budget.

This work uses commit `880a394` as the source baseline. The baseline executable
applies only the syntax-equivalent `8aa3a3e` Rust compatibility change needed to
build with the available toolchain. Source-size comparisons remain against the
exact `880a394` tree.

Polyhedral optimization is out of scope for this branch. Its retained
experimental home is `experiment/polyhedral-8aa3a3e`.

## Non-goals

- Do not identify benchmarks by function name, symbol spelling, input value,
  argument count, source string, or environment.
- Do not hard-code benchmark results or use undefined behavior.
- Do not reintroduce deleted backends or alternate optimization pipelines.
- Do not add a new crate, workspace member, dependency, or parallel pass
  framework.
- Do not make MemorySSA-lite or SCEV-lite prove facts they do not model.
- Do not make all MIR passes iterate to a global fixed point.
- Do not require assembly identity from the scheduling tranche. A useful pass
  schedule is expected to change optimized assembly.

## Optimization Admission Report

### 1. Target metric

Primary runtime metric:

- BOOM v3 full 60-case performance suite.
- Geometric-mean runtime regression at most 2%.
- Stable individual-case regression at most 5%.

Compiler quality metrics:

- At least 20% fewer MIR leaf-pass invocations or leaf-pass time.
- At least 20% fewer MIR analysis builds.
- Less than 10% reduction in MIR work rejects the behavior-changing schedule.
- The original tranche estimate was at most 63,500 production Rust lines.
  Admission testing showed that the 63,668-line input checkpoint already
  exceeded it and that restoring `huffman` required a smaller generic Machine
  global-anchor transform. The documented revised ceiling is 64,500 lines.
- The repository-wide 40,000-line goal is a later milestone, not justification
  for deleting proven optimization value in this tranche.

### 2. Baseline command and result

Baseline source: `880a394`.

The executable baseline is built in an isolated worktree after applying only
the syntax-equivalent `8aa3a3e` compatibility patch:

```sh
CARGO_TARGET_DIR=/tmp/starlight-baseline-880a394-target \
  cargo build --release
sha256sum /tmp/starlight-baseline-880a394-target/release/compiler
```

The frozen artifact directory is:

```text
temp_result/pass-pipeline-refactor/baseline-880a394/
```

The manifest records the source commit, compatibility patch, compiler hash,
toolchain, production line count, test results, pass statistics, assembly, and
performance results. Behavior-changing edits must not begin until that manifest
is complete enough to evaluate the stop gate below.

### 3. Hot-path evidence

The current dirty candidate was compiled over all 60 performance cases with:

```sh
compiler CASE.sy --emit-mir -o CASE.mir -O1 \
  --verify-each --print-pass-stats --time-passes
```

Observed current-pipeline behavior:

- Every performance case executes exactly two outer MIR loop-pipeline rounds.
- Both outer rounds report a change for every performance case.
- `simplify-cfg` runs 960 times, or 16 times per case.
- `copy-prop` runs 420 times, or 7 times per case.
- scalar canonicalization runs 360 times, or 6 times per case.
- local CSE runs 240 times, or 4 times per case.
- `InlineSmall` runs 240 times, or 4 times per case.
- load/store forwarding runs 180 times, or 3 times per case.
- dominated-load CSE and repeated-load materialization each run twice per case;
  their second occurrence changes 0 of 60 cases.
- high-level loop transforms never need the second outer round in the 60-case
  suite; the second round's useful work is scalar cleanup and loop strength
  reduction.
- induction-variable simplification changes 0 of 200 performance and
  functional compilations.

Measured MIR leaf-pass time over the 60 cases is 842,427 microseconds:

| Pass | Time (us) | Share |
| --- | ---: | ---: |
| load/store forwarding | 337,854 | 40.10% |
| dominated-load CSE | 122,107 | 14.49% |
| loop global promotion | 93,034 | 11.04% |
| repeated-load materialization | 54,946 | 6.52% |
| scalar canonicalization | 46,952 | 5.57% |
| CFG simplification | 26,156 | 3.10% |
| loop strength reduction | 25,075 | 2.98% |
| LICM | 17,674 | 2.10% |

Analysis builds over the same suite are:

| Analysis | Builds |
| --- | ---: |
| CFG | 945 |
| alias | 909 |
| loop info | 888 |
| dominators | 888 |
| SCEV | 474 |
| value range | 465 |
| MemorySSA-lite | 435 |
| loop nest | 381 |
| loop access | 162 |

The evidence localizes the problem to pipeline orchestration and invalidation,
not to parser, HIR, LIR, register allocation, or emission.

### 4. Cost model

The current driver pays for:

1. repeated whole-function snapshots;
2. global analysis invalidation after a function-local mutation;
3. duplicated scalar cleanup around many loop transforms;
4. unconditional re-execution of memory passes;
5. a second complete 22-child loop group used to discover only cleanup and
   strength-reduction opportunities;
6. cumulative pass counters that make repeated occurrences hard to attribute.

The replacement pays for one original-loop worklist per structured transform,
one bounded scalar-cleanup fixed point when explicitly requested, and
function-local invalidation based on exact change categories.

### 5. Expected upper bound

Removing known no-op duplicate passes and preventing cross-function invalidation
can remove more than 20% of leaf invocations and analysis rebuilds. Runtime
speedups are not assumed: the runtime goal is preserving generated-code quality
while reducing infrastructure cost and source complexity.

### 6. Correctness risks

- Under-reporting a change may retain a stale analysis.
- Over-reporting a change recreates the current compile-time problem.
- A new phase order may hide a loop shape previously exposed by a full rerun.
- Reusing a mutated loop worklist may transform newly-created loops repeatedly.
- Moving memory passes may violate alias or MemorySSA-lite assumptions.
- Combining induction-variable work with strength reduction may widen legality
  accidentally.
- Stats changes may break pass bisection or diagnostic stability.

Mitigations are exact change categories, centralized preservation rules,
per-pass verification, original-loop worklists, existing legality helpers,
targeted negative tests, and assembly/performance comparison.

### 7. Benchmark protocol

For baseline and candidate:

1. record source commit/diff, toolchain, release binary SHA-256, and production
   line count;
2. run `cargo fmt --check` and `cargo test`;
3. compile representative scalar, memory, loop, and IPO cases through the real
   CLI with `--verify-each --verify-mir-each --verify-ssa-each --verify-lir`;
4. compile all functional and extended-functional cases;
5. collect all 60 performance-case MIR dumps, assembly, pass stats, and timing;
6. compare pass invocations, per-occurrence counters, analysis builds, assembly,
   instruction shape, and external static cost;
7. run the full performance suite under the same harness and machine settings;
8. treat QEMU timing as an iteration signal only and BOOM v3 as authoritative.

### 8. Abort condition

Before behavior-changing edits, stop and attribute existing changes if the
current dirty candidate relative to the frozen baseline exceeds:

- 2% geometric-mean runtime regression;
- 5% stable individual-case regression; or
- any correctness failure.

After scheduling changes, reject or revise the schedule if:

- runtime exceeds those same limits;
- MIR leaf work falls by less than 10%;
- analysis builds fall by less than 10%;
- any verifier, unit, functional, or extended-functional case fails; or
- production Rust source exceeds the documented revised 64,500-line ceiling.

## Implementation

### Tranche A: freeze the baseline

1. Create a detached worktree at `880a394`.
2. Apply only the `8aa3a3e` syntax-equivalent compatibility hunk.
3. Build a release compiler and record its hash and toolchain.
4. Save functional results, all 60 performance MIR/assembly outputs, pass stats,
   and timings.
5. Run the unchanged dirty candidate with the same protocol.
6. Apply the admission stop gate before editing scheduling behavior.

The compatibility patch is not counted as a baseline source change and must not
be copied into unrelated files.

### Tranche B: make pass effects explicit

Replace preservation-as-change-detection with an explicit outcome:

```rust
enum PassOutcome {
    Program(ChangeSet),
    Functions(BTreeMap<SymbolId, ChangeSet>),
}
```

`ChangeSet` has independent categories:

- CFG structure;
- scalar values/statements;
- address expressions;
- memory effects;
- locals;
- function list/call graph.

Required invariants:

- `PassOutcome::changed()` is the only source for pass scheduling decisions.
- `PreservedAnalyses` is derived centrally from `ChangeSet`.
- Passes do not hand-author inconsistent preservation sets.
- A function-local result invalidates only that function's cached analyses.
- Program/call-graph changes invalidate the program-scoped analyses they affect.
- Existing stable pass names and diagnostic flags remain unchanged.

The `FunctionPassDriver` must snapshot, execute, verify, and invalidate one
function at a time. It must not pre-clone every function before running a pass.

### Tranche C: make statistics attributable

Record one stats entry per:

- pass invocation;
- phase;
- local fixed-point iteration;
- counter delta.

Group time is inclusive; leaf time is exclusive. Printed totals must not repeat
cumulative counters at each occurrence. Preserve stderr-only output and
`STARLIGHT_MIR_MAX_PASSES` prefix-bisection behavior.

### Tranche D: make counted loops an on-demand shape query

Keep SCEV responsible for scalar recurrences (`AddRec`) only. Remove its eager
per-function `counted_loops` map.

Add the on-demand query to `mir::core::loop_shape`:

```rust
analyze_counted_loop(function, cfg, natural_loop, scev)
    -> Option<CountedLoop>
```

It reuses the shared canonical-loop, preheader, latch, induction, and compare
helpers. Consumers ask for a counted loop only for the loop currently under
consideration. Tests must cover increasing/decreasing loops, swapped operands,
non-unit steps where supported, multiple exits, non-invariant bounds, and
ambiguous induction variables.

### Tranche E: merge induction canonicalization into strength reduction

Move the useful, general induction rewrite candidates from
`scalar_strength.rs` into the existing loop-strength-reduction
candidate/legality/rewrite path. Delete the separate pass after its tests cover
the merged implementation.

Do not broaden legality. Preserve legacy pass-name aliases only where required
for debugging and bisection compatibility.

### Tranche F: replace the global loop with explicit phases

Use these phases:

1. Entry canonicalization:
   CFG simplification, deferred-zero handling, large-zero-loop handling,
   constant folding, overwrite recognition, scalar cleanup.
2. IPO:
   global evaluation and small-function inlining; run a second inline step only
   when the first exposes a call-graph opportunity.
3. Region and memory:
   region formation plus one memory cleanup group.
4. Loop canonicalization and motion:
   loop simplification, global hoisting, LICM.
5. Structured loop transforms:
   stencil interior versioning, branch-reduction jam, unroll-and-jam and
   branchless loop; run cleanup only after an actual change.
6. Loop scalar lowering:
   merged induction/strength reduction before simple unroll, then carried-store
   handling and pure-call loop optimization. This preserves the canonical
   single-step induction for SCEV before factor unrolling duplicates it.
7. Post-loop scalar/global work:
   bitwise/global promotion, modular and recursive guards.
8. Late cleanup:
   one dominated-load CSE and one repeated-load materialization; conditional
   scalar/memory follow-up after Boolean CFG changes.

The scalar cleanup fixed point is:

```text
SimplifyCfg
ConstFold
ScalarCanonicalization
CopyProp
DeadTemp
```

It is bounded to eight iterations and terminates as soon as the group reports
no change. `CseLocal` runs once afterward; including it in the fixed point
oscillates with copy propagation. No other phase gets an implicit global fixed
point.

Memory cleanup is:

```text
LoadStoreForward
ReuseUpdateStoreAddress
DeadStoreElimination
```

Each high-level loop transform walks a worklist of natural-loop headers captured
at that transform's entry. Newly-created loops are not requeued in the same
transform invocation.

Every non-obvious scheduling decision must have a `// PERF:` comment naming the
measured waste or benchmark mechanism.

## Files expected to change

- `src/mir/pass_manager.rs`: outcomes, invalidation, per-function driver,
  invocation stats, and fixed-point support.
- `src/mir/analysis/lib.rs`: central analysis preservation/invalidation mapping.
- `src/mir/analysis/scev.rs`: retain recurrences, remove eager counted loops.
- `src/mir/core/loop_shape.rs`: on-demand counted-loop analysis.
- `src/mir/passes/pipeline.rs`: explicit phase schedule and conditional cleanup.
- `src/mir/passes/loop_group.rs`: remove whole-group repetition and expose
  focused loop phase/group behavior.
- `src/mir/passes/loop/loop_strength_reduction.rs` and related split modules:
  merge induction canonicalization candidates.
- `src/mir/passes/loop/scalar_strength.rs`: remove after migration.
- `src/mir/passes/lib.rs`: registrations and compatibility aliases.
- MIR analysis/pass tests and architecture/pipeline documentation.

This list is a boundary, not permission for broad rewrites. A file changes only
after its call path is proven relevant.

## Validation matrix

| Tranche | Correctness | Mechanism | Performance |
| --- | --- | --- | --- |
| A | baseline tests | hashes/artifacts | full baseline suite |
| B-C | pass-manager and invalidation tests | asm identity for infra-only patch; stats audit | compile-time stats |
| D | SCEV/loop-shape tests | dump and analysis-build comparison | compile-time stats |
| E | LSR and negative legality tests | targeted MIR/assembly | selected loop cases |
| F | all tests and functional suites | full MIR/assembly diff and static cost | full 60-case suite |

Final completion requires:

```sh
cargo fmt --check
cargo test
compiler Test_Cases/functional/00_main.sy -S -o /tmp/00_main.s -O1 \
  --verify-each --verify-mir-each --verify-ssa-each --verify-lir
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh \
  functional Test_Cases/functional temp_result/pass-pipeline-refactor/functional
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh \
  functional Test_Cases/h_functional temp_result/pass-pipeline-refactor/hfunctional
```

The final report also includes changed files, `git diff --stat`, production line
count, pass/analysis deltas, performance deltas, remaining risk, and
`git status --short --branch`.

## Implemented result

The production pipeline now uses function-local `PassOutcome` values and exact
`ChangeSet` categories. Analysis preservation is derived centrally, per-pass
counter entries contain invocation deltas, and the function driver executes and
invalidates one function at a time. SCEV retains scalar add recurrences while
`analyze_counted_loop` constructs normalized loop-control facts on demand.

The separate scalar-strength pass and the repeated 22-child loop group are
gone. The loop schedule uses explicit producer/consumer ordering, conditional
memory cleanup, and a bounded scalar fixed point with local CSE outside the
iteration. `LoopStrengthReduce` runs before factor unrolling so it consumes a
canonical single-step induction; this recovered the general large-row cursor
case without a constant, function, or benchmark-name special case.

Measured over all 60 performance inputs, relative to the pre-refactor
`candidate-anchor` schedule:

| Metric | Before | After | Delta |
| --- | ---: | ---: | ---: |
| MIR leaf-pass invocations | 6,720 | 5,418 | -19.4% |
| MIR leaf-pass time | 877,073 us | 518,933 us | -40.8% |
| MIR analysis builds | 5,547 | 2,601 | -53.1% |
| Total generated assembly lines | 18,417 | 18,323 | -94 |

The frozen `880a394` QEMU run scored `94.542253761`; the comparable final run
scored `94.537471241`. Runtime geometric-mean delta was `+0.006%` over all 60
cases. For the 34 cases where baseline and candidate spread were both at most
3%, the geometric-mean delta was `+0.003%`; the worst stable case was
`h-8-01` at `+4.844%`, inside the 5% gate. QEMU remains an iteration signal;
BOOM v3 validation is still required.

Correctness validation passed `cargo test`, the verifier-enabled CLI smoke
compile, `100/100` functional cases, `40/40` extended-functional cases, and
`60/60` performance output comparisons.

Production Rust source is 64,227 physical lines versus 90,427 at `880a394`, a
net reduction of 26,200 lines (29.0%). This satisfies the revised 64,500-line
tranche ceiling but not the repository-wide 40,000-line goal; 24,227 lines
remain for later evidence-gated infrastructure consolidation.
