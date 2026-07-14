---
name: optimizing-starlight
description: Use when analyzing, planning, implementing, reviewing, or validating performance optimizations in the StarLight SysY-to-RV64GC compiler, including pass strictification, shape-driven general transforms, external assembly cost estimation, hotspot selection, and bounded benchmark validation.
---

# Optimizing StarLight Performance

## Outcome

Produce the smallest production patch that changes a proven hot code path, preserves every required invariant, and delivers an above-noise benefit in final RV64GC assembly or target-runner performance.

Measurement infrastructure is evidence, not the deliverable. When implementation is requested, do not finish with only scripts, dashboards, plans, or a disconnected prototype: patch the real compiler path, add focused tests, and validate the emitted assembly.

## Load the right context

Always read the repository `AGENTS.md`, run `git status --short --branch`, and identify pre-existing changes before doing anything else.

Then read:

- [Project map](references/project-map.md) for pipeline ownership, current passes, diagnostics, and test locations.
- [External cost model](references/external-cost-model.md) before estimating or claiming benefit.
- [Optimization catalog](references/optimization-catalog.md) when choosing, strictifying, or reviewing a pass.
- [Validation ladder](references/validation-ladder.md) before selecting samples or running tests.
- [Report templates](references/report-templates.md) before admission and final handoff.

Read each selected reference completely. All project facts must be checked against current source and `docs/compiler-architecture.md`; reference files guide discovery but do not override the repository.

## Non-negotiable boundaries

1. **Keep the global cost model outside the compiler.** It consumes final assembly, pass statistics, and repeated runtime artifacts to rank and calibrate optimization candidates. Do not add a compiler-wide `cost_model.rs` or make compilation depend on benchmark results.
2. **Keep legality inside the compiler.** CFG, dominance, range, alias, SCEV, loop-access, dependence, MemorySSA, liveness, and target constraints prove whether a rewrite is valid. The external cost model never grants legality.
3. **Allow only local profitability guards inside a pass.** Fixed growth budgets, use-count thresholds, register-pressure guards, and the existing allocator-local spill heuristic may prevent pathological rewrites. They are not a global performance oracle.
4. **Generalize from shape, never identity.** Case and family names may select evidence. Compiler behavior must depend only on IR, analysis, ABI, and target facts—never filenames, function names, source text, or benchmark names.
5. **Advance one causal hypothesis at a time.** Do not land loop transforms, GVN/PRE, inlining, and backend peepholes together. Isolate the first mechanism with the highest evidence-weighted upper bound.
6. **Do not optimize below noise.** If the expected whole-program benefit cannot exceed measured variance, or the touched path is not hot, stop without patching.

## Required workflow

Copy and maintain this tracker for every implementation task:

```text
Optimization progress:
- [ ] 1. Preserve worktree and map the real call path
- [ ] 2. Freeze the target metric, baseline, and samples
- [ ] 3. Complete the Optimization Admission Report
- [ ] 4. Localize one missed opportunity through final assembly
- [ ] 5. Separate legality, profitability, rewrite, and cleanup
- [ ] 6. Add focused positive, negative, and pressure tests
- [ ] 7. Patch the real pipeline minimally
- [ ] 8. Validate the mechanism on frozen samples
- [ ] 9. Compare external cost and repeated runtime evidence
- [ ] 10. Escalate validation once, then report or abort
```

### 1. Preserve and map

- Record dirty and untracked files. Do not overwrite unrelated work.
- Start from the public entry in `src/lib.rs`, then follow the actual `-O1` route to the suspected layer.
- Inspect the current pass, its analysis requests, invalidation behavior, cleanup neighbors, tests, counters, and final lowering.
- Verify that the capability is genuinely missing. Prefer strictifying the existing pass when its rewrite is sound but candidate discovery, proof precision, cleanup, or pressure gating is too weak.

### 2. Freeze evidence before code

Choose a fixed set of three samples:

- **Positive:** exposes the intended general IR shape.
- **Negative:** nearly matches but violates one legality precondition.
- **Pressure/edge:** exposes code growth, register pressure, unusual exits, calls, alias uncertainty, or low trip count.

Record their exact source paths, compiler revision/binary, flags, runner, repetition count, warmup, output paths, and noise. Do not change this set mid-iteration to hide a regression.

### 3. Pass the optimization admission gate

Before editing compiler behavior, fill all eight fields in the [Optimization Admission Report](references/report-templates.md#optimization-admission-report):

1. target metric;
2. baseline command and result;
3. hot-path evidence;
4. external cost-model delta;
5. expected upper bound;
6. correctness risks and proof sources;
7. benchmark protocol;
8. abort condition.

Also state the general IR shape, current responsible code path, likely files, and what will prove the patch works.

Reject admission when any field is speculative, the upper bound is below noise, or the only evidence is total static instruction count.

### 4. Localize one causal mechanism

Trace the same sample through the nearest useful representations:

```text
source shape -> MIR/SSA/LIR facts -> pass decision and rejection counter
             -> Machine IR/RA effect -> final RV64GC assembly -> runtime signal
```

Use dumps, verifiers, pass stats, timing, and `STARLIGHT_MIR_MAX_PASSES` only to prove responsibility. If the IR changes but final assembly does not, move the investigation downstream or stop; do not claim an optimization.

Translate examples into compiler predicates. For example, “matrix case” is evidence for an affine nested-loop hypothesis; the legal predicate must be expressed using loop shape, SCEV, access functions, alias/dependence facts, trip information, and target constraints.

### 5. Design in four explicit parts

Every transform design must identify:

- **Candidate discovery:** which structural or analysis facts find opportunities.
- **Legality:** the exact equivalence invariant; unknown facts reject.
- **Local profitability guard:** only the conservative budget needed to avoid obvious regressions.
- **Rewrite and cleanup:** mutation, preserved analyses, verifier boundary, and cleanup passes needed to expose the final win.

Never let a profitability estimate compensate for missing legality. Loop reordering needs dependence proof; memory motion needs alias and clobber proof; signed arithmetic needs semantic/range proof; machine motion needs ABI, physical-register, memory, and implicit-operand proof.

### 6. Write focused tests first

Add the smallest failing test at the owning layer before implementation:

- analysis fact: `tests/mir_analysis.rs` or the relevant analysis test;
- MIR transform: `tests/mir_passes.rs`;
- SSA transform: `tests/ssa.rs`;
- LIR cleanup: `tests/lir.rs`;
- lowering, machine, RA, or emission: `tests/mir_riscv.rs`.

The positive test proves the intended rewrite. The negative test proves the most dangerous rejection. The pressure test proves the budget or live-range/code-size guard. Do not weaken an existing assertion merely to admit the candidate.

### 7. Patch the real path

- Keep the patch scoped to one analysis/transform mechanism and its tests.
- Use existing data structures and pass infrastructure; do not introduce a parallel backend or disconnected replacement module.
- Add rejection counters for important unknown or unsupported cases.
- Preserve/invalidate analyses precisely.
- Put a `// PERF:` comment at every non-obvious rewrite boundary, naming saved hot work, added cost, and proof facts.
- Follow repository Rust constraints: no speculative allocation/cloning, error swallowing, unjustified panic/unwrap, new dependency, or undocumented unsafe/atomic behavior.

### 8. Validate by escalation

Follow the [validation ladder](references/validation-ladder.md). During the edit loop, run only the exact unit test, the three frozen samples, their verifier/stats commands, and the smallest benchmark subset that measures the mechanism.

Escalate only when both are true:

- the intended mechanism is visible in pass counters and final assembly; and
- the estimated or measured delta exceeds the frozen noise threshold without an offsetting spill, branch, call, memory, dependency, or code-size regression.

Run broad functional suites and the full performance set only at the final integration gate, not after every edit.

### 9. Decide with external evidence

Apply the [external cost model](references/external-cost-model.md) to baseline and candidate final assembly. Use repeated BOOM v3 measurements for the performance claim; QEMU is an iteration signal.

Choose exactly one outcome:

- **Keep:** correctness passes, the mechanism survives lowering, and benefit is above noise.
- **Revise once:** mechanism is visible but a specific downstream cost offsets it; change only that causal issue.
- **Abort:** legality is incomplete, final assembly is unchanged, benefit is below noise, or two focused iterations fail to improve the admitted metric.

Do not broaden the patch to rescue a failed candidate.

### 10. Report evidence

Use the [final handoff template](references/report-templates.md#final-optimization-handoff). Include changed files, targeted and broad tests, before/after mechanism data, runtime/noise, remaining risk, and final git status.

Never claim “faster” from a cleaner IR dump, pass application count, or smaller static assembly alone.

## Stop immediately when

- the current code path has not been proven relevant;
- a source/function/case name is needed to recognize the optimization;
- alias, dependence, overflow, call effects, loop exits, ABI, or register effects remain unknown;
- the expected whole-program upper bound is below benchmark noise;
- final assembly removes one cost but adds an unmeasured spill, memory, branch, dependency, or code-size cost;
- unrelated dirty changes overlap the required files;
- the request is diagnosis/review only and does not authorize mutation.

In these cases, return a rejected-admission report with the missing evidence or invariant instead of writing speculative code.
