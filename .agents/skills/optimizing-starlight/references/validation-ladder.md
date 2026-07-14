# Bounded Validation Ladder

## Contents

- Principles
- Freeze a three-sample set
- Sample-shape guide
- Level 0: read-only localization
- Level 1: one failing focused test
- Level 2: one-sample IR and assembly loop
- Level 3: focused test binary and frozen samples
- Level 4: targeted runtime subset
- Level 5: local integration gate
- Level 6: final broad correctness gate
- Level 7: final performance gate
- Noise and comparison rules
- Failure handling
- Validation record

## Principles

- Match validation cost to current uncertainty.
- Run the smallest check that can falsify the current hypothesis.
- Freeze sample identities and protocol before implementation.
- Require a visible mechanism before spending on broad runtime tests.
- Expand scope once per successful stage; do not bounce repeatedly between tiny and full suites.
- Keep correctness and performance evidence separate.
- BOOM v3 is the performance target. QEMU is an iteration signal.

Do not start by running all functional and performance cases. Full suites cannot localize a missed pass and make every edit expensive.

## Freeze a three-sample set

Every behavior-changing optimization begins with exactly three roles:

| Role | Purpose | Required property |
| --- | --- | --- |
| positive | prove candidate discovery and rewrite | contains the general shape and should change |
| legality-negative | prove conservative rejection | differs by one dangerous precondition |
| pressure/edge | expose offsetting cost or unusual CFG/data behavior | high pressure, low reuse, calls, aliases, exits, or code growth |

Prefer existing unit-test builders for precise invariants and existing `.sy` cases for end-to-end effects. Add a new test source only when no existing test can isolate the invariant; integrate it into the appropriate test file/suite rather than creating a demo path.

Record:

```text
baseline revision/binary:
candidate revision/binary:
positive case:
negative case:
pressure case:
flags:
runner/environment:
warmups and repetitions:
noise/spread:
artifact roots:
```

## Sample-shape guide

These are evidence probes only:

| Shape | Possible positive probes | Negative/pressure design |
| --- | --- | --- |
| affine nested addressing | `01_mm2`, `many_mat_cal-2`, `conv2d-1`, `transpose2` | aliasing write, unknown call, non-canonical exit, single-use/high-pressure recurrence |
| inlining/constant exposure | `03_sort1`, `huffman-01` | recursion, address-sensitive parameter, large callee/code growth |
| recursion/call pressure | `knapsack_naive-1` | deep/indirectly changing recursion, many live call-crossing values |
| scalar/boolean cleanup | `h_functional/29_long_line` | non-boolean operands, signed boundary, high live-range pressure |
| memory redundancy | `crypto-1`, array-heavy matrix cases | may-alias store or unknown call between memory operations |
| branch/switch shape | `if-combine*`, `huffman-01` | sparse range, side effects, excessive duplication |

Do not choose all cases in a family during the edit loop. One representative plus one transfer case is normally enough before the targeted runtime subset.

## Level 0: read-only localization

Goal: prove relevance before any patch or expensive test.

```sh
git status --short --branch
rg -n "PASS_OR_CONCEPT|rejected_|candidates_" src tests docs
```

Read the pass, analysis dependencies, pipeline neighbors, relevant tests, and final lowering. Inspect existing benchmark artifacts only if their compiler identity is known; historical summaries nominate work but do not prove the current baseline.

Stop if the touched path is not responsible or the opportunity already disappears before it.

## Level 1: one failing focused test

Goal: establish RED at the owning semantic boundary.

Examples:

```sh
cargo test --test mir_analysis NEW_ANALYSIS_TEST -- --exact
cargo test --test mir_passes NEW_PASS_TEST -- --exact
cargo test --test ssa NEW_SSA_TEST -- --exact
cargo test --test lir NEW_LIR_TEST -- --exact
cargo test --test mir_riscv NEW_BACKEND_TEST -- --exact
```

Confirm the failure is caused by the missing fact/rewrite, not a syntax error, wrong test filter, or unsupported input. Add one legality-negative test before loosening a proof gate.

During implementation, rerun only these exact tests until green.

## Level 2: one-sample IR and assembly loop

Goal: prove the pass changes the intended representation and survives lowering.

Build once:

```sh
cargo build
```

Choose commands for the owning layer:

```sh
target/debug/compiler Test_Cases/performance/01_mm2.sy --emit-mir -o /tmp/01_mm2.mir -O1 --verify-mir-each --print-pass-stats --time-passes
target/debug/compiler Test_Cases/performance/01_mm2.sy --emit-ssa -o /tmp/01_mm2.ssa -O1 --verify-ssa-each
target/debug/compiler Test_Cases/performance/01_mm2.sy --emit-lir -o /tmp/01_mm2.lir -O1 --verify-lir
target/debug/compiler Test_Cases/performance/01_mm2.sy -S -o /tmp/01_mm2.s -O1 --verify-each --print-pass-stats
```

Use `--dump-before <pass>` and `--dump-after <pass>` when a single pass decision is unclear. Use:

```sh
STARLIGHT_MIR_MAX_PASSES=N target/debug/compiler CASE.sy -S -o /tmp/case-pN.s -O1 --print-pass-stats
```

to bisect MIR pipeline responsibility. Do not add an alternate backend or environment-gated pipeline.

Required observations:

- intended candidate/applied/rejected counters;
- verifier success at the affected layer;
- expected IR mutation;
- expected final assembly mutation;
- no obvious offsetting spill, frame, branch, call, memory, or code-size signal.

If final assembly is unchanged, do not escalate to runtime benchmarking.

## Level 3: focused test binary and frozen samples

Goal: cover nearby invariants without running the entire project.

Run the owning integration-test binary with a narrow filter:

```sh
cargo test --test mir_analysis scalar_evolution
cargo test --test mir_passes loop_address_strength
cargo test --test ssa global_cse
cargo test --test lir address
cargo test --test mir_riscv spill
```

Use only the filter that matches the patch; the strings above are examples and must be checked against current test names.

Compile the positive, legality-negative, and pressure/edge samples with the relevant verifier and stats. Compare baseline and candidate assembly using the same compiler flags and a reviewable diff.

Mechanism gate:

- positive changes as intended;
- negative remains unchanged/rejected for the documented reason;
- pressure sample stays under growth/pressure guard;
- no new verifier error;
- the final assembly cost named in admission moves in the expected direction.

## Level 4: targeted runtime subset

Goal: determine whether the isolated mechanism produces an above-noise iteration signal.

Use `BENCH_CASES` to run only the frozen representative/transfer cases. Keep before and after settings identical. Example protocol using the repository's documented full-strength repetition settings:

```sh
BENCH_CASES="01_mm2 many_mat_cal-2 transpose2" \
RUNS=5 BENCH_ITERATIONS=3 BENCH_WARMUP_RUNS=1 \
STARLIGHT_DOCKER_BUILD=0 \
scripts/docker-test.sh bench Test_Cases/performance temp_result/opt-baseline
```

Run the same command for the candidate with a different output root. If the existing image is unavailable or compiler identity cannot be fixed, report that limitation instead of silently changing protocol.

Summarize existing artifacts:

```sh
python3 scripts/perf-dashboard.py temp_result/opt-baseline/summary.tsv --limit 20
python3 scripts/perf-dashboard.py --diff temp_result/opt-baseline/summary.tsv temp_result/opt-candidate/summary.tsv --limit 20
scripts/bench-hotspots.sh --limit 20 temp_result/opt-candidate/summary.tsv
```

Use a smaller repetition count only for a disposable smoke signal, never for the admission baseline or final claim. Label it explicitly and do not compare protocols with different settings.

Pass this level only when:

- the targeted metric improves beyond its measured spread/noise;
- the transfer case with the same shape does not contradict the hypothesis;
- raw ASM features match the external cost explanation;
- correctness status remains PASS.

## Level 5: local integration gate

Goal: catch repository-wide Rust/test interactions once the mechanism is positive.

Run once per candidate patch, after Levels 1–4:

```sh
cargo fmt --check
cargo test
```

For CLI/pipeline/backend changes, also compile at least one functional source through the real output contract:

```sh
target/debug/compiler Test_Cases/functional/00_main.sy -S -o /tmp/00_main.s -O1 --verify-each
```

Do not repeat Level 5 after comment-only or report-only edits unless those edits affect generated inputs or commands.

## Level 6: final broad correctness gate

Goal: validate semantics before integration, once the focused performance signal is positive.

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/opt-final-functional
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/opt-final-hfunctional
```

For a narrow backend or arithmetic risk, run the smallest relevant hotspot smoke mode before the broad suites:

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-hotspot-suite.sh smoke temp_result/opt-final-smoke
```

Do not claim completion if either broad correctness suite fails. Diagnose the first relevant failure with the smallest reproducer rather than rerunning both suites unchanged.

## Level 7: final performance gate

Goal: validate reach and prevent regressions outside the frozen subset.

Only after Levels 1–6 pass:

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/opt-final-performance
python3 scripts/perf-dashboard.py --diff temp_result/opt-baseline-performance/summary.tsv temp_result/opt-final-performance/summary.tsv --limit 0
```

The baseline full-performance artifact must use the same revision identity and protocol rules as the candidate. If no comparable baseline exists, generate one before the patch or report that the full performance claim is unverified.

Use BOOM v3 target measurements for the final performance statement. Report Docker/QEMU separately as local evidence.

## Noise and comparison rules

- Use the same source cases, stdin, compiler flags, runner, CPU allocation, timeout, warmups, repetitions, and aggregation.
- Preserve per-case results; do not rely only on a family or global mean.
- Estimate noise from repeated baseline runs or the harness spread fields.
- Treat a delta within noise as neutral, not a win.
- Investigate high-spread cases before using them to tune a threshold.
- Compare geometric means only over the same PASS case set unless a mismatch is explicitly explained.
- Do not drop a regressing case after seeing candidate results.
- Keep raw summary, assembly, stats, and diff paths in the final report.

## Failure handling

| Failure | Next action |
| --- | --- |
| focused test fails unexpectedly | fix/localize it; do not run broader tests |
| verifier fails | reduce to the owning layer and inspect invariant/analysis invalidation |
| pass sees no candidate | inspect canonicalization and analysis facts; do not tune profitability |
| pass applies but final ASM is unchanged | inspect cleanup/lowering/RA; stop runtime testing |
| ASM target cost improves but runtime is neutral | check frequency, dependency height, pressure, cache, and noise; allow one causal revision |
| pressure sample regresses | tighten local guard or abort; do not special-case the sample |
| targeted runtime regresses | abort or revert the single candidate before broad suites |
| broad correctness fails | isolate first failure; preserve artifacts; no performance claim |
| full performance regresses elsewhere | assess causal shape and abort if the admitted tradeoff did not include it |

Two focused iterations with no above-noise result end the candidate. Start a new admission report for a different mechanism.

## Validation record

Record every command as:

```text
level:
command:
revision/binary:
sample set:
result:
artifact:
decision:
```

The final handoff must distinguish commands actually run from commands merely recommended.
