# StarLight Compiler Fuzzing

This directory contains the reproducible fuzzing protocol for the compiler.

## Layers

- PR: `fuzz/manifests/pr.json` uses only checked-in corpus files. It is offline and deterministic.
- Nightly: `fuzz/manifests/nightly.json` invokes Csmith and YARPGen. Missing tools are recorded as `SKIP`, and a required run fails. If an installed generator successfully produces an `expect=accept` differential case whose helper/header/multi-translation-unit shape cannot be passed to StarLight without changing semantics, the row is `FAIL unsupported-generator-shape`.
- Weekly: `fuzz/manifests/weekly.json` enables the C-Reduce wrapper for failing cases. Missing `creduce` is recorded as `SKIP`, and a required run fails.
- Type Spec: `generator=type-spec` is a deterministic corpus lane that uses the
  same compiler invocation, classification, artifact, and reducer machinery as
  every other source case. It does not run a second descriptor-only harness.

C-Reduce predicates use absolute paths for the runner and compiler, carry the
selected profile, CommonC feature set, extensible type feature set, target,
QEMU VLEN, vector policy, and timeout.
The runner snapshots a configured Type Spec as `type-spec.json` in the case
artifact. Reducer predicates locate that snapshot relative to `predicate.sh`,
so reproductions do not depend on the manifest's original Type Spec path.

## Manifest paths and Type Specs

Manifests use strict JSON schema version 2. The only top-level fields are
`schema_version`, `lane`, `requirements`, and `cases`; duplicate or unknown
JSON fields are rejected. `requirements` fixes a whole-lane minimum, named
per-bucket `minimum_executed` values, and a global `maximum_inconclusive`.
Every case has a stable `id` and declared `bucket`. Feature sets, modes, and
generator options are JSON arrays, so shell tokenization is never part of the
manifest format.

Csmith and YARPGen cases may declare either one decimal `seed` or a
`seed_range` object containing positive `start` and `count` integers. A range
expands deterministically in ascending order; the concrete ID is
`<template-id>-<seed>`. A range contains at most 10,000 seeds, the expanded
manifest contains at most 10,000 cases, and seeds are limited to positive
63-bit values. Generator options cannot override the recorded seed or output
path. Execution minima are checked after expansion, so a compact manifest
cannot claim coverage merely because a generator was invoked once.

For generated accept differentials only, `oracle-timeout`,
`oracle-inconclusive`, and `oracle-undefined-behavior` consume the explicit
inconclusive budget instead of blaming StarLight. They do not count as
executed. Both the lane and bucket execution minima must still be met, and a
run fails if the budget is exceeded. Missing tools, generator/adapter rejects,
reference compile rejects, completion failures, and every candidate-side
failure remain hard failures and cannot consume this budget.

Accept cases must not declare a rejection. Reject cases must declare exactly
one executable mode plus the precise `expected_mode` and `expected_class`.
Crashes, verifier failures, timeouts, link/runtime failures, and miscompiles
cannot be listed as expected rejections. An executed rejection with a different
class fails instead of being accepted by a broad diagnostic allowlist.

`type_features`, `type_spec`, and `reference_case` are optional case fields.
`type_features` is passed as `--type-features`; `type_spec` is passed as
`--type-spec`. Existing `case` and optional `reference_case` source paths keep
their repository-root-relative meaning. A relative `type_spec` is resolved
against the directory containing the manifest. Absolute paths must remain
inside the repository for the run to be reproducible.

Execution target fields are strict and default to the scalar configuration:

| Field | Scalar case | RVV case |
| --- | --- | --- |
| `target` | `scalar-rv64gc` | `rvv10-fixed:<bits>` or `rvv10-scalable:<minimum-bits>` |
| `qemu_vlen` | omitted | required power of two from 128 through 65536 |
| `vector_policy` | `none` | `optional`, `required`, or `fallback` |

A fixed target requires an equal QEMU VLEN; a scalable target allows any QEMU
VLEN at least as large as its declared minimum. `required` adds
`--require-vector` to the O1 candidate and therefore fails unless a real vector
candidate is emitted. `fallback` first performs a forced-vector probe that must
fail with the precise no-plan diagnostic, then compiles and executes the normal
optional O1 path. Unexpectedly vectorizing a fallback case is a failure because
it invalidates the case's intended legality boundary.

The deterministic PR lane contains exactly 70 cases: 9 legacy corpus cases,
21 Type Spec cases, 28 scalar semantic differentials, 8 required RVV
differentials, and 4 RVV fallback differentials. The vector cases cover fixed
and scalable targets, QEMU VLEN 128 and 256, loop tails, SLP, add/sub/mul,
bitwise DAGs, and rejection for division, reduction, non-unit induction, and
calls. Every semantic differential also enables per-stage verification.

The nightly lane expands 120 Csmith seeds and 100 YARPGen seeds, and requires
at least 100 completed differentials from each generator, with at most 20
inconclusive generated programs in total. The weekly lane expands 1,200 fresh
seeds from each generator, requires at least 1,000 completed differentials in
each generator bucket, and retains the two deterministic reducer checks. The
per-generator buckets prevent success in one generator from hiding zero or
insufficient execution in the other.

Reference compilers never receive source whose configured aliases only exist
in a Type Spec. A differential Type Spec row must provide `reference_case`, an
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
python3 scripts/fuzz-runner.py run --manifest fuzz/manifests/pr.json --out temp_result/fuzz-pr
python3 scripts/fuzz-runner.py run --manifest fuzz/manifests/nightly.json --out temp_result/fuzz-nightly
python3 scripts/fuzz-runner.py run --manifest fuzz/manifests/weekly.json --out temp_result/fuzz-weekly
scripts/docker-fuzz.sh pr temp_result/docker-fuzz-pr
```

Runs are fail-closed by default: an empty manifest, a missing required tool, or
any `SKIP` outside the bounded generated-oracle policy makes the command fail.
For an explicitly optional local capability probe, add `--allow-skip`; the
`SKIP` rows remain visible in `summary.tsv`. CI and release gates must not use
this option.

Every run loads the strict, repository-local
`fuzz/toolchains/rv64gc-v1.json` policy unless `--toolchain-policy` names a
different repository-local policy. The policy admits only the listed compiler,
emulator, generator, and reducer version families. A used tool whose reported
version does not match is a pre-execution `toolchain-version-mismatch`; a
missing tool remains an explicit per-case `SKIP missing-tool`, so coverage and
bucket accounting still expose the missing work. `toolchain-validation.json`
records the required-tool set and every match decision, while `toolchain.txt`
binds the exact resolved executable path, full first version line, and binary
SHA-256. Changing the policy is therefore visible and changing a binary within
an allowed package family is still distinguishable in artifacts.

The Docker image pins its Ubuntu base digest, installs Clang, Csmith, C-Reduce,
the RISC-V GNU toolchain, and QEMU, and builds YARPGen from commit
`2d09a39bd13903b6163753e31180099312328afa` with a fixed build timestamp.
`scripts/docker-fuzz.sh` deliberately uses those container tools rather than
forwarding host tool paths.

## Runtime oracle

Differential rows use a target-matched matrix, not native host executables.
RISC-V GCC and Clang each compile the ordinary-C reference at `-O0` and `-O2`
for RV64GC/LP64D with stack protection disabled because the completion binary
is intentionally linked without libc. StarLight compiles the test source at O0
and O1. Scalar cases use RV64GC; RVV candidates use RV64GCV and the manifest's
explicit QEMU VLEN, while their reference assembly remains scalar RV64GC. All
six assemblies are linked with `fuzz/runtime/rv64-completion.S` and executed by
the same case-specific QEMU process model. The four reference results must
agree before they can judge StarLight; a reference rejection is
`oracle-reject`, and a reference disagreement is `oracle-inconclusive`. All are
visible rows. Only the generated-program classes admitted by the bounded
policy above may be non-blocking; deterministic corpus rows and every
`oracle-reject` remain blocking.

Before those four reference results are admitted, the same GCC/Clang O0/O2
matrix is compiled with non-recovering UndefinedBehaviorSanitizer trap mode and
executed through the completion protocol. A trap or nonzero runtime result is
`oracle-undefined-behavior`; it excludes the candidate instead of blaming
StarLight. Sanitizer compilation, execution, and command artifacts are retained
under the `sanitizer-{gcc,clang}-{o0,o2}` directories.

Csmith is invoked with a fixed scalar, no-pointer, no-aggregate, no-qualifier
profile. Its generated kernel is adapted only at the external harness boundary:
the checked checksum calls are redirected to
`fuzz/runtime/csmith-2.3.0.c`, while GCC, Clang, StarLight O0, and StarLight O1
all compile the same adapted kernel and link the same runtime. The adapter
records input/output/runtime hashes and rejects any unrecognized directive,
wrapper signature, qualifier, literal, or block-static shape instead of
rewriting it speculatively.

The runtime harness writes exactly one 40-byte little-endian completion record
and then exits zero:

| Offset | Size | Meaning |
| ---: | ---: | --- |
| 0 | 8 | magic `STLRUN1\\0` |
| 8 | 4 | schema version `1` |
| 12 | 4 | flags, currently zero |
| 16 | 8 | zero-extended low 32 bits of `main`'s result |
| 24 | 8 | result XOR `0x9e3779b97f4a7c15` |
| 32 | 8 | terminal marker `COMPLETE` |

The runner requires the exact length, all sentinels, zero result padding, the
checksum, an empty stderr stream, and a zero QEMU exit status. Truncation,
trailing output, or a corrupt field is `invalid-completion`; a nonzero runtime
exit is `runtime-nonzero`; termination by signal is `runtime-crash`. This keeps
the program result separate from the harness/process status and prevents a
crash, partial write, or coincidentally matching prefix from becoming a pass.

Result directories are no-clobber. Each run writes:

- `summary.tsv`: source/configuration identity, raw Type Spec hash, expected
  outcome, stable expectation match, mode, status, class, and artifact path.
- `coverage.json`: actual pass, failure, execution, and inconclusive counts,
  checked against immutable lane/bucket minima and the maximum inconclusive
  budget declared by the manifest.
- `toolchain.txt`: git, compiler, manifest, referenced Type Spec hashes, and
  the exact resolved path, binary hash, and reported version of every tool.
- `toolchain-validation.json`: policy identity, the tools required by this
  manifest, missing tools, version match results, and exact binary identities.
- per-case artifacts: input, `case-metadata.txt`, snapshotted Type Spec,
  command lines, stdout, stderr, diffs, reference policy, and reducer
  predicates when applicable.

## Classification

- `unsupported-syntax`: StarLight rejected syntax/profile/features outside the selected CommonC gate.
- `invalid-type-spec`: strict JSON parsing or Type Spec validation rejected the descriptor.
- `missing-type-spec`: a manifest referenced a Type Spec that could not be snapshotted.
- `configured-source-no-reference`: differential comparison was skipped because no ordinary-C equivalent source was supplied.
- `oracle-reject`: GCC or Clang rejected a candidate, so it has no usable differential oracle.
- `oracle-inconclusive`: the GCC/Clang O0/O2 target results disagreed.
- `oracle-undefined-behavior`: a non-recovering target UBSan run trapped or exited nonzero.
- `oracle-timeout`: a reference compilation or execution exceeded its timeout.
- `oracle-runtime-fail`: a reference executable failed its completion protocol.
- `invalid-completion`: a StarLight executable emitted an incomplete, corrupt, or noisy completion record.
- `runtime-nonzero`: the StarLight executable or runtime harness exited nonzero.
- `runtime-crash`: the StarLight executable terminated by signal.
- `toolchain-version-mismatch`: a required tool exists but is outside the checked-in version policy.
- `compiler-crash`: StarLight process crashed or panicked.
- `verifier-fail`: `--verify-each` reported verifier failure.
- `no-vector-plan`: a forced RVV admission probe found no legal or lowerable
  vector candidate; this is accepted only for a declared `fallback` case.
- `unexpected-vectorization`: a declared fallback case unexpectedly produced a
  vector candidate and must be reviewed or reclassified.
- `timeout`: command exceeded the configured timeout.
- `miscompile`: references agreed but StarLight output differed.
- `missing-tool`: a fuzz/reduction/runtime tool was unavailable. This fails a
  required run; it is only non-blocking under the explicit local
  `--allow-skip` mode.
- `unsupported-generator-shape`: an installed generator produced a helper/header/multi-translation-unit program that the current StarLight one-file CLI adapter cannot preserve.

Generated programs are not silently discarded. Every skip or failure is reflected in `summary.tsv`; default runs cannot succeed with skipped or zero cases.
