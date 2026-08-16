# StarLight Compiler Fuzzing

This directory contains the reproducible fuzzing protocol for the compiler.

## Layers

- PR: `fuzz/manifests/pr.tsv` uses only checked-in corpus files. It is offline and deterministic.
- Nightly: `fuzz/manifests/nightly.tsv` invokes Csmith and YARPGen when installed. Missing tools are recorded as `SKIP`. If an installed generator successfully produces an `expect=accept` differential case whose helper/header/multi-translation-unit shape cannot be passed to StarLight without changing semantics, the row is `FAIL unsupported-generator-shape` so nightly cannot go green with zero differential coverage.
- Weekly: `fuzz/manifests/weekly.tsv` enables the C-Reduce wrapper for failing cases. Missing `creduce` is recorded as `SKIP`.

C-Reduce predicates use absolute paths for the runner and compiler, carry the
selected profile, feature set, and timeout, and locate the reduced source by
its basename in C-Reduce's per-invocation working directory.

## Commands

```sh
python3 scripts/fuzz-runner.py run --manifest fuzz/manifests/pr.tsv --out temp_result/fuzz-pr
python3 scripts/fuzz-runner.py run --manifest fuzz/manifests/nightly.tsv --out temp_result/fuzz-nightly
python3 scripts/fuzz-runner.py run --manifest fuzz/manifests/weekly.tsv --out temp_result/fuzz-weekly
scripts/docker-fuzz.sh pr temp_result/docker-fuzz-pr
```

Result directories are no-clobber. Each run writes:

- `summary.tsv`: `seed`, `generator`, `profile`, `features`, `mode`, `status`, `class`, `artifact_dir`.
- `toolchain.txt`: git, compiler, manifest, and tool metadata.
- per-case artifacts: input, command lines, stdout, stderr, diffs, and reducer predicates when applicable.

## Classification

- `unsupported-syntax`: StarLight rejected syntax/profile/features outside the selected CommonC gate.
- `invalid-ub-filter`: host reference compilers rejected or disagreed on a generated program.
- `compiler-crash`: StarLight process crashed or panicked.
- `verifier-fail`: `--verify-each` reported verifier failure.
- `timeout`: command exceeded the configured timeout.
- `miscompile`: references agreed but StarLight output differed.
- `missing-tool`: an optional fuzz/reduction/runtime tool was unavailable.
- `unsupported-generator-shape`: an installed generator produced a helper/header/multi-translation-unit program that the current StarLight one-file CLI adapter cannot preserve.

Generated programs are not silently discarded. Every skip or failure is reflected in `summary.tsv`.
