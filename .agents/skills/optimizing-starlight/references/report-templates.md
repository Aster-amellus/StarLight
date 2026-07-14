# Optimization Report Templates

## Contents

- Optimization Admission Report
- Candidate design record
- Rejected-admission report
- Iteration evidence record
- Final optimization handoff

Use these templates as minimum content. Replace every bracketed field; do not leave placeholders in a completed report.

## Optimization Admission Report

```markdown
# Optimization Admission: <single mechanism>

## 1. Target metric

- Primary metric:
- Target runner:
- Secondary mechanism metrics:
- Noise definition:

## 2. Baseline command and result

- Source revision/compiler identity:
- Exact command:
- Result:
- Artifact paths:

## 3. Hot-path evidence

- Representative shape:
- Positive/negative/pressure samples:
- Current compiler path:
- Pass counter/dump evidence:
- Final ASM/runtime cost:

## 4. External cost model

- Saved hot work:
- Added setup/work:
- Code-footprint effect:
- Register-pressure/spill risk:
- Memory/control/dependency effect:
- Frequency source and confidence:
- Estimated benefit interval:

## 5. Expected upper bound

- Reach:
- Removable fraction:
- Realization factor:
- Whole-program upper bound:
- Why it exceeds noise:

## 6. Correctness risks

- Algebraic/semantic invariant:
- CFG/loop invariant:
- Alias/memory invariant:
- ABI/register invariant:
- Unknown facts that reject:

## 7. Benchmark protocol

- Frozen cases:
- Flags and runner:
- Warmups/repetitions:
- Targeted checks:
- Final escalation gates:

## 8. Abort condition

- Correctness stop:
- Mechanism stop:
- Pressure/code-size stop:
- Noise/runtime stop:
- Maximum focused iterations:

## Patch boundary

- Likely files:
- Existing pass to strictify or reason for a new pass:
- Focused tests to add first:
- Exact evidence that will prove success:
```

Admission result must be one of:

```text
ADMITTED — every field is evidenced and the optimistic upper bound exceeds noise.
REJECTED — name the missing hot-path evidence, invariant, measurable benefit, or isolation boundary.
```

## Candidate design record

```markdown
# Candidate Design: <mechanism>

## Missed opportunity

- General IR/Machine shape:
- Current pass/rejection:
- Why existing cleanup does not expose it:

## Candidate discovery

- Required structures/facts:
- Candidate key/deduplication:
- Rejection counters:

## Legality

- Equivalence statement:
- Dominance/availability proof:
- Range/overflow proof:
- Alias/clobber/dependence proof:
- Loop/exit/live-out proof:
- ABI/physical-register proof:

## Local profitability guard

- Pathology being prevented:
- Compile-time inputs:
- Growth/pressure/use threshold:
- Negative/pressure test:

## Rewrite and cleanup

- Mutation:
- Analysis invalidation/preservation:
- Verifier boundary:
- Required cleanup:
- Expected final ASM delta:

## External decision

- Candidate rank:
- Expected benefit interval:
- Offsetting costs to inspect:
- Abort signal:
```

The external cost estimate belongs only in the final section. It must not appear as a legality premise.

## Rejected-admission report

Use this instead of speculative code:

```markdown
# Optimization Not Admitted: <candidate>

- Requested outcome:
- Inspected code path:
- Evidence collected:
- Missing proof or hot-path fact:
- Expected upper bound versus noise:
- Why scripts/IR cleanliness/static count are insufficient:
- Smallest next measurement or analysis needed:
- Files unchanged:
- Git status:
```

## Iteration evidence record

```markdown
# Optimization Iteration <N>

- Baseline revision/binary:
- Candidate revision/binary:
- Single causal change:
- Focused tests:
- Positive candidate/applied stats:
- Negative rejection stats:
- Pressure guard stats:
- Final ASM feature delta:
- Runtime delta and spread:
- New offsetting cost:
- Decision: keep | revise once | abort
- Reason:
```

Never record several independent pass changes as one causal iteration.

## Final optimization handoff

```markdown
# Optimization Result: <mechanism>

## Outcome

- Status: kept | aborted | blocked by missing target evidence
- Primary measured benefit:
- Target runner and noise:
- General shape affected:

## What changed

- Production compiler path:
- Analysis/legality change:
- Transform/cleanup change:
- Focused tests added:
- Important rejection behavior retained:

## Why it is correct

- Equivalence invariant:
- Alias/dependence/range/loop proof:
- ABI/register proof where applicable:
- Analysis invalidation and verifier evidence:

## Why it is profitable

- External cost-model prediction:
- Before/after final ASM features:
- Before/after repeated runtime and spread:
- Upper bound versus observed result:
- QEMU/local signal separated from BOOM v3 result:

## Validation actually run

- Focused tests:
- Frozen sample commands:
- Targeted benchmark subset:
- `cargo fmt --check` / `cargo test`:
- Broad functional suites:
- Full performance suite:

## Files and repository state

- Changed files and responsibilities:
- `git diff --stat`:
- Unrelated pre-existing changes preserved:
- Final `git status --short --branch`:

## Remaining risk

- Unmodeled target behavior:
- Unsupported shapes and rejection behavior:
- Follow-up candidate requiring a new admission report:
```

If a broad or target-level command was not run, say so directly. Do not list it as implied validation.
