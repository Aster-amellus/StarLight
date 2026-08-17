# StarLight Compiler Fuzzing

This directory contains the reproducible fuzzing protocol for the compiler.

## Layers

- PR: `fuzz/manifests/pr.tsv` uses only checked-in corpus files. It is offline and deterministic.
- Nightly: `fuzz/manifests/nightly.tsv` invokes Csmith and YARPGen. Missing tools are recorded as `SKIP`, and a required run fails. If an installed generator successfully produces an `expect=accept` differential case whose helper/header/multi-translation-unit shape cannot be passed to StarLight without changing semantics, the row is `FAIL unsupported-generator-shape`.
- Weekly: `fuzz/manifests/weekly.tsv` enables the C-Reduce wrapper for failing cases. Missing `creduce` is recorded as `SKIP`, and a required run fails.
- Type Spec: `generator=type-spec` is a deterministic corpus lane that uses the
  same compiler invocation, classification, artifact, and reducer machinery as
  every other source case. It does not run a second descriptor-only harness.

C-Reduce predicates use absolute paths for the runner and compiler, carry the
selected profile, CommonC feature set, extensible type feature set, and timeout.
The runner snapshots a configured Type Spec as `type-spec.json` in the case
artifact. Reducer predicates locate that snapshot relative to `predicate.sh`,
so reproductions do not depend on the manifest's original Type Spec path.

## Manifest paths and Type Specs

`type_features`, `type_spec`, and `reference_case` are optional TSV columns.
`type_features` is passed as `--type-features`; `type_spec` is passed as
`--type-spec`. Existing `case` and optional `reference_case` source paths keep
their repository-root-relative meaning. A relative `type_spec` is resolved
against the directory containing the manifest. Absolute paths must remain
inside the repository for the run to be reproducible.

Host compilers never receive source whose configured aliases only exist in a
Type Spec. A differential Type Spec row must provide `reference_case`, an
equivalent expansion written as ordinary C. Without one, the row is explicitly
`SKIP configured-source-no-reference` and `reference-policy.txt` records why.

The PR manifest includes valid v1 descriptors in two field/alias orders plus
deterministic mutations for unknown versions and fields, duplicate and missing
fields, invalid and keyword identifiers, and duplicate aliases. The two valid
orders exercise equivalent source behavior; normalized-hash equality is also
asserted by the Type Spec Rust unit tests. The 8 MiB input boundary is tested
by the Type Spec unit test and a small fuzz-runner simulation rather than by
checking a multi-megabyte fixture into the repository.

## Commands

```sh
python3 scripts/fuzz-runner.py run --manifest fuzz/manifests/pr.tsv --out temp_result/fuzz-pr
python3 scripts/fuzz-runner.py run --manifest fuzz/manifests/nightly.tsv --out temp_result/fuzz-nightly
python3 scripts/fuzz-runner.py run --manifest fuzz/manifests/weekly.tsv --out temp_result/fuzz-weekly
scripts/docker-fuzz.sh pr temp_result/docker-fuzz-pr
```

Runs are fail-closed by default: an empty manifest, a missing required tool, or
any other `SKIP` row makes the command fail. For an explicitly optional local
capability probe, add `--allow-skip`; the `SKIP` rows remain visible in
`summary.tsv`. CI and release gates must not use this option.

Result directories are no-clobber. Each run writes:

- `summary.tsv`: source/configuration identity, raw Type Spec hash, expected
  outcome, stable expectation match, mode, status, class, and artifact path.
- `toolchain.txt`: git, compiler, manifest, referenced Type Spec hashes, and
  tool metadata.
- per-case artifacts: input, `case-metadata.txt`, snapshotted Type Spec,
  command lines, stdout, stderr, diffs, reference policy, and reducer
  predicates when applicable.

## Classification

- `unsupported-syntax`: StarLight rejected syntax/profile/features outside the selected CommonC gate.
- `invalid-type-spec`: strict JSON parsing or Type Spec validation rejected the descriptor.
- `missing-type-spec`: a manifest referenced a Type Spec that could not be snapshotted.
- `configured-source-no-reference`: differential comparison was skipped because no ordinary-C equivalent source was supplied.
- `invalid-ub-filter`: host reference compilers rejected or disagreed on a generated program.
- `compiler-crash`: StarLight process crashed or panicked.
- `verifier-fail`: `--verify-each` reported verifier failure.
- `timeout`: command exceeded the configured timeout.
- `miscompile`: references agreed but StarLight output differed.
- `missing-tool`: a fuzz/reduction/runtime tool was unavailable. This fails a
  required run; it is only non-blocking under the explicit local
  `--allow-skip` mode.
- `unsupported-generator-shape`: an installed generator produced a helper/header/multi-translation-unit program that the current StarLight one-file CLI adapter cannot preserve.

Generated programs are not silently discarded. Every skip or failure is reflected in `summary.tsv`; default runs cannot succeed with skipped or zero cases.
