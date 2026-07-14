# External Assembly Cost Model

## Contents

- Purpose and boundary
- Three distinct decision systems
- Inputs and outputs
- Benefit equation
- Feature set
- Frequency and critical-path estimates
- Calibration protocol
- Candidate admission
- Interaction with compiler-local guards
- Worked examples
- Failure modes
- Cost-model checklist

## Purpose and boundary

The project-wide cost model is an **external analysis of final RV64GC assembly and repeated runtime artifacts**. Its job is to:

- identify which hot cost dominates a sample shape;
- estimate the maximum available win;
- rank independent optimization projects;
- detect downstream regressions such as spills or code growth;
- calibrate static signals against BOOM v3 measurements;
- decide whether an observed result is above noise.

It does not run in the compiler, choose semantics, or make an unsafe transform legal. Do not add a global `src/cost_model.rs`, pass benchmark data into compilation, or make pass behavior depend on case identity.

Store measurement artifacts outside `src/`, normally under a named `temp_result/<experiment>/` directory. Existing read-only summaries such as `scripts/perf-dashboard.py` and `scripts/bench-hotspots.sh` can report final assembly mix; verify their current CLI before use.

## Three distinct decision systems

Do not collapse these systems:

| System | Location | Question | May use runtime data? |
| --- | --- | --- | --- |
| Legality analysis | compiler | Is the rewrite equivalent for every permitted input? | No |
| Pass-local guard | compiler pass/algorithm | Is this obviously non-pathological under conservative static bounds? | No |
| External cost model | measurement workflow | Which legal candidate is likely to improve final target performance, and did it do so? | Yes |

Examples of legality facts: dominance, reaching definitions, range, alias, clobber, SCEV, dependence, loop exits, liveness, ABI, physical-register constraints.

Examples of pass-local guards: maximum clone size, minimum use count, maximum duplicated blocks, known trip-count threshold, live-range/pressure cap, allocator spill priority.

Examples of external decisions: choose address recurrence work before branch cleanup; reject a patch whose removed shifts became spill reloads; recalibrate the branch penalty after target measurements.

## Inputs and outputs

### Required inputs

For the same frozen sample set, collect:

- source revision and compiler binary identity;
- exact flags and pass pipeline;
- final StarLight assembly before and after;
- pass counters explaining candidate/rejection/application counts;
- static assembly features by function or hot region when possible;
- repeated runtime, spread, warmup, runner, and environment;
- target/family aggregation rule;
- correctness status.

Dynamic profiles, hardware counters, or simulator counters improve frequency and dependency estimates when available, but are not required for the first static ranking.

### Required output per candidate

The cost model must emit or document:

```text
candidate:
target shape:
primary saved cost:
offsetting costs:
frequency/confidence:
estimated upper bound:
observed final-asm delta:
observed runtime delta and spread:
decision: keep | revise once | abort
reason:
```

The output ranks legal candidates. It never supplies a legality proof.

## Benefit equation

Use a positive-is-better benefit decomposition:

```text
EstimatedBenefit =
    SavedDynamicWork
  + SavedCallAndControlCost
  + SavedMemoryTraffic
  + SavedCriticalPathCost
  - AddedSetupWork
  - AddedCodeFootprint
  - AddedRegisterPressure
  - AddedMemoryOrControlRisk
```

For block- or loop-aware estimation:

```text
SavedDynamicWork = sum_over_regions(Frequency(region) * RemovedCost(region))
AddedSetupWork   = sum_over_regions(Frequency(region) * AddedCost(region))
```

Weights are target-calibrated model parameters, not correctness constants. Do not invent exact BOOM cycle values from intuition. Begin with ordinal/high-low weights, preserve the unweighted feature deltas, then fit or adjust weights using repeated target measurements.

When frequency is unknown, report an interval:

```text
lower bound: one execution or proven minimum trip count
central estimate: loop-depth/trip proxy stated explicitly
upper bound: hot-region dominance assumption stated explicitly
```

Reject a candidate whose optimistic upper bound is below measured noise.

## Feature set

Keep raw deltas alongside any weighted score.

| Feature | Why it matters | Typical evidence |
| --- | --- | --- |
| calls/returns | ABI saves, argument moves, control disruption | `call`, prologue/epilogue, call-adjacent moves |
| conditional/unconditional branches | taken-path work and misprediction exposure | branch count and loop/CFG position |
| loads/stores | LSU/cache demand and alias-constrained latency | opcode mix and address base |
| frame references | spills, reloads, stack-resident values | memory operands using `sp`/`s0` |
| spill/reload events | direct RA regression | allocator trace plus frame traffic |
| address materialization | repeated base/index work | `la`/`lla`, shifts, multiplies, add chains |
| integer mul | execution cost and dependency | `mul*` in hot region |
| div/rem | high-latency/unpipelined exposure | `div*`/`rem*` in hot region |
| moves/materialization | copy pressure and temporary live ranges | `mv`, `li`, address producers |
| dependency height | serial latency even with equal instruction count | def-use chain in Machine/assembly |
| live ranges/pressure | probability of eviction or spill | Machine liveness and RA trace |
| static code bytes/instructions | I-cache and fetch footprint | function/section size, not source lines |
| branch layout | fallthrough and long-branch expansion | final labels and emitted branches |

Total static instruction count is a secondary footprint feature. A lower count is not automatically faster; a patch may remove independent ALU work while adding a longer dependency chain or hot reloads.

## Frequency and critical-path estimates

### Frequency hierarchy

Prefer evidence in this order:

1. target hardware or faithful runner counters;
2. instrumented/dynamic execution counts;
3. proven constant trip counts;
4. SCEV/range-derived bounds;
5. loop-depth and CFG probability proxies;
6. static count with an explicit low-confidence label.

Do not multiply by an arbitrary “hot loop” constant without recording its origin.

### Critical path

Count removed instructions separately from removed serial latency. A useful static approximation:

- build def-use chains for the hot Machine/assembly region;
- identify load-use, multiply/divide-use, address-to-memory, compare-to-branch, and recurrence chains;
- compare the longest relevant before/after chain;
- note independent instructions that can cover latency;
- account for scheduler and RA changes before claiming a shorter path.

## Calibration protocol

1. Freeze compiler revisions, samples, flags, runner, environment, repetitions, and warmups.
2. Measure baseline noise before fitting a weight or accepting a candidate.
3. Collect raw feature deltas and repeated BOOM v3 runtime deltas.
4. Calibrate weights on completed, causally isolated patches; do not train and judge on one sample only.
5. Validate on a different representative case with the same general IR shape.
6. Preserve rejected and neutral results so the model does not learn only successful examples.
7. Recalibrate when target microarchitecture, ABI, compiler pipeline, or benchmark protocol changes materially.

QEMU can reject obvious regressions and provide a relative iteration signal. It cannot establish the final BOOM v3 performance claim.

## Candidate admission

For each independent candidate, compute:

- **Reach:** fraction of measured hot time or hot families containing the general shape.
- **Removable fraction:** fraction of that region's cost the transform can remove.
- **Realization factor:** expected survival through lowering, scheduling, and RA.
- **Risk discount:** uncertainty from frequency, cache behavior, pressure, or incomplete target calibration.

Amdahl-style upper bound:

```text
WholeProgramUpperBound <= Reach * RemovableFraction * RealizationFactor
```

Use the bound to order work, not to promise a result. Admit only when:

- the touched code is on the hot route;
- the legal transform can remove a named final-assembly cost;
- optimistic upper bound exceeds noise;
- offsetting features are measurable;
- the representative sample set contains positive, negative, and pressure cases;
- the candidate can be isolated from other transformations.

## Interaction with compiler-local guards

The compiler may retain small deterministic guards required by a transform or algorithm, for example:

- reject inlining above a fixed IR growth budget;
- require repeated address use before creating a recurrence local;
- reject block duplication above a CFG-size limit;
- avoid a Machine schedule that raises a known pressure bound;
- use the existing allocator-local `MachineSpillCostModel` to prioritize spills.

These guards must use compile-time facts, have focused tests, and explain the protected failure mode. They must not import external benchmark weights, family names, or a global performance score.

If a local heuristic needs target calibration, calibrate it externally, then encode the smallest stable threshold with a `// PERF:` comment and tests. Keep the external evidence path in the change report.

## Worked examples

### Address recurrence

Hypothesis: replace repeated `base + ((iv * stride + offset) << scale)` in a hot loop with preheader initialization and one latch increment.

External estimate:

```text
saved: per-iteration mul/shift/add/address materialization
added: one preheader seed + one recurrence update per iteration
risk: longer live range, extra vreg, spill/reload, exit repair
observable win: fewer hot address-chain ops with no added frame refs
```

Compiler proof still requires recognized induction, stable base/stride, safe integer semantics, supported loop shape, and unchanged memory order. A favorable estimate cannot waive those facts.

### Inlining and constant exposure

Hypothesis: inline a small hot helper to remove calls and expose constant division/branches.

External estimate:

```text
saved: call/return, argument moves, newly folded branches/div-rem
added: duplicated body and increased caller pressure/code bytes
risk: I-cache growth and spills erase call savings
observable win: fewer calls plus downstream simplification in final assembly
```

The pass-local guard caps clone count and size. The external model decides whether this optimization project is worth pursuing and whether the final result paid off.

### Misleading instruction-count win

A patch removes four independent integer operations but introduces one hot reload followed immediately by a dependent use. Static count may fall while LSU demand and critical-path latency rise. The cost model must expose both deltas and refuse a “faster” claim until repeated runtime confirms it.

## Failure modes

Reject or downgrade confidence when:

- before/after artifacts use different flags, runners, samples, or warmups;
- the summary mixes multiple source revisions without immutable identity;
- only static total instructions are available;
- pass stats show the mechanism did not run;
- final assembly is unchanged;
- a favorable family average hides a targeted-case regression outside noise;
- the model assigns semantic safety based on score;
- target weights are copied from a different microarchitecture without calibration;
- sample names appear in compiler logic.

## Cost-model checklist

- [ ] External to compiler-wide behavior
- [ ] Raw feature deltas retained
- [ ] Frequency source and confidence stated
- [ ] Critical path and register pressure considered
- [ ] Weights calibrated rather than invented
- [ ] BOOM v3 used for final claim
- [ ] QEMU labeled as iteration signal
- [ ] Upper bound exceeds noise
- [ ] Legality proven independently
- [ ] Final assembly mechanism visible
- [ ] Offset costs measured
- [ ] Keep/revise/abort decision recorded
