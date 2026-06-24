# Loop Optimization Strictification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for execution, or superpowers:executing-plans if working inline. Execute one checkbox at a time, run the listed validation before each commit, and stop on the first correctness regression.

**Goal:** Strictify multi-loop optimization by making LoopStrengthReduce consume shared SCEV and LoopAccess affine facts first, then strengthen DependenceAnalysis into a conservative proof stack for future loop transforms.

**Architecture:** Route A is first: improve the real MIR loop-address optimization path, using shared affine/SCEV/LoopAccess facts and explicit legality/profitability gates. Route C is second: improve dependence proof quality without enabling interchange, tiling, RVV, bitfold recognition, or benchmark-name/source-name matching in this plan.

**Tech Stack:** Rust 1.85, StarLight MIR analyses, MIR pass manager, existing RV64GC backend, `cargo test`, `cargo fmt --check`, `scripts/docker-test.sh`, performance cases under `Test_Cases/performance`.

---

## Scope

This plan is intentionally narrow.

In scope:

- Route A: shared loop-address representation, richer SCEV affine queries, LoopAccess-driven LoopStrengthReduce candidate generation, strict legality/profitability comments, asm-level validation on multi-loop performance cases.
- Route C: conservative DependenceAnalysis taxonomy plus integer-affine GCD/SIV rejection proofs. These proofs only allow "no dependence" conclusions when the math is decisive.
- Documentation updates for the actual pipeline and comments for non-obvious performance invariants.
- Commit-sized changes with validation evidence.

Out of scope:

- Loop interchange, tiling, strip mining, boundary split, unroll-and-jam, RVV emission, vector planning, bitfold recognition, special casing `_and`, `_xor`, `idx`, `matmul`, `conv2d`, `huffman`, `knapsack`, or any benchmark/source-name trigger.
- Direct use of LLVM/Polly code or LLVM framework pieces. LLVM names and docs are reference material only.
- Broad pass-pipeline rewrites beyond wiring the new analysis facts into the existing `LoopStrengthReduce` path.

## Optimization Admission Report

1. Target metric

Primary metric:

- Geometric mean of GCC-O3-relative scores for multi-loop performance cases:
  `01_mm*`, `matmul*`, `many_mat_cal-*`, `conv2d-*`, `transpose*`.

Secondary metrics:

- Full `Test_Cases/performance` GCC-O3 geometric mean.
- Full `Test_Cases/performance` GCC-O2 geometric mean.
- Static RV64GC assembly deltas in the selected hot kernels.
- Pass stats for candidate discovery, rejection, and application.

2. Baseline command and result

Run these commands before the first implementation patch:

```sh
git status --short --branch
cargo fmt --check
cargo test
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/loop-strict-functional-baseline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/loop-strict-hfunctional-baseline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/loop-strict-performance-baseline
awk 'BEGIN{FS="\t"} NR>1 && $1 ~ /^(01_mm|matmul|many_mat_cal|conv2d|transpose)/ && $7+0>0 {n++; s+=log($7)} END{printf("MULTILOOP_O3_GMEAN %.9f n=%d\n", exp(s/n), n)}' temp_result/loop-strict-performance-baseline/gcc-O3/summary.tsv
awk 'BEGIN{FS="\t"} NR>1 && $1 ~ /^(01_mm|matmul|many_mat_cal|conv2d|transpose)/ && $7+0>0 {n++; s+=log($7)} END{printf("MULTILOOP_O2_GMEAN %.9f n=%d\n", exp(s/n), n)}' temp_result/loop-strict-performance-baseline/gcc-O2/summary.tsv
```

Current known baseline from the prior benchmark artifact:

```text
FULL_O3_GMEAN 93.477458928
FULL_O2_GMEAN 102.636502694
MULTILOOP_O3_GMEAN 92.054671664 n=15
MULTILOOP_O2_GMEAN 102.965341053 n=15
```

3. Hot-path evidence

Use these commands to collect pre-patch assembly and pass stats:

```sh
mkdir -p temp_result/loop-strict-asm-baseline
target/debug/compiler Test_Cases/performance/01_mm2.sy -S -o temp_result/loop-strict-asm-baseline/01_mm2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-baseline/01_mm2.stats
target/debug/compiler Test_Cases/performance/many_mat_cal-2.sy -S -o temp_result/loop-strict-asm-baseline/many_mat_cal-2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-baseline/many_mat_cal-2.stats
target/debug/compiler Test_Cases/performance/conv2d-1.sy -S -o temp_result/loop-strict-asm-baseline/conv2d-1.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-baseline/conv2d-1.stats
target/debug/compiler Test_Cases/performance/transpose2.sy -S -o temp_result/loop-strict-asm-baseline/transpose2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-baseline/transpose2.stats
```

Expected pre-patch signals:

- `01_mm2`: `loop_accesses_seen` is high, but `candidates_applied` is low relative to indexed memory operations. The hot assembly still contains repeated `la`, `slli`, and add chains around matrix bases.
- `many_mat_cal-2`: several candidates apply, but multi-loop O3 score stays near the low 80s.
- `conv2d-1`: boundary branches remain; this plan does not remove them. The route-A win must come from stricter address recurrence and affine fact sharing.
- `transpose2`: address-expression quality and dependence conservatism are the limiting facts.

4. Cost model

LoopStrengthReduce is admitted only when it removes repeated loop-body address work from a hot loop:

- Saved cost: one or more per-iteration multiply/shift/add address chains or repeated base materializations.
- Added cost: preheader setup plus latch increments for recurrence values.
- Legal only when the affine address expression is loop-invariant except for one recognized induction dimension or when the existing rewrite path proves the stronger invariant it already relies on.
- Profitable only when estimated saved dynamic operations exceed setup and latch costs under the existing loop depth/trip-count evidence.

Each non-obvious performance rewrite must contain a `// PERF:` comment explaining the operation saved, the added setup/latch cost, and the analysis facts that make the rewrite legal.

5. Expected upper bound

Route A expected upper bound:

- Multi-loop GCC-O3 geometric mean: +2 to +4 score points if more affine indexed loops enter the existing LSR rewrite path.
- Full performance GCC-O3 geometric mean: +0.5 to +2 score points because the target subset is 15 cases out of the performance set.
- No expected win for recursive/control-heavy cases from this plan.

Route C expected upper bound:

- Direct runtime impact is limited until subsequent transforms consume the new dependence proofs.
- Immediate value is reducing false "unknown dependence" cases for subsequent interchange/tiling admission while keeping unsafe transforms disabled.

6. Correctness risks

- Address equivalence: a rewritten pointer recurrence must name the same memory element as the original `Place::Index` expression for every executed iteration.
- Overflow: affine arithmetic with detected overflow must reject optimization. It must not be silently wrapped into a proof.
- Loop path shape: preheader, latch, exits, and induction updates must match the rewrite assumptions.
- Alias and dependence: writes must not move across possible clobbers. Route A only rewrites address computation, not memory order.
- Register pressure: added recurrence locals can hurt backend allocation even without spills in the current sample. Profitability must reject low-use or high-setup candidates.
- Contest compliance: no source-name, function-name, benchmark-name, or shape-specific shortcut. A transformation is allowed only from IR facts and algebraic invariants.

7. Benchmark protocol

For each semantic commit:

```sh
cargo fmt --check
cargo test
target/debug/compiler Test_Cases/performance/01_mm2.sy -S -o temp_result/loop-strict-current/01_mm2.s -O1 --print-pass-stats 2> temp_result/loop-strict-current/01_mm2.stats
target/debug/compiler Test_Cases/performance/many_mat_cal-2.sy -S -o temp_result/loop-strict-current/many_mat_cal-2.s -O1 --print-pass-stats 2> temp_result/loop-strict-current/many_mat_cal-2.stats
```

Before the final commit:

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/loop-strict-functional-final
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/loop-strict-hfunctional-final
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/loop-strict-performance-final
awk 'BEGIN{FS="\t"} NR>1 && $1 ~ /^(01_mm|matmul|many_mat_cal|conv2d|transpose)/ && $7+0>0 {n++; s+=log($7)} END{printf("MULTILOOP_O3_GMEAN %.9f n=%d\n", exp(s/n), n)}' temp_result/loop-strict-performance-final/gcc-O3/summary.tsv
```

8. Abort condition

Stop and report instead of patching further when any of these occurs:

- Functional or h-functional Docker tests fail.
- A rewrite cannot be explained by a documented invariant in `SCEV`, `LoopAccess`, `DependenceAnalysis`, or the existing LSR legality checks.
- Multi-loop O3 geometric mean regresses by more than benchmark noise after all intended cleanup passes run.
- Static assembly shows extra address recurrences without removing repeated hot-loop address operations.
- The only justification for an optimization is a benchmark/function/file name.

## Files To Change

- `src/mir/analysis/affine.rs`
  - Add small helper methods needed by loop-address and dependence proofs.
- `src/mir/analysis/loop_address.rs`
  - New shared normalized loop-address expression type. This is a real analysis data model, not a parallel replacement path.
- `src/mir/analysis/lib.rs`
  - Export the new loop-address module.
- `src/mir/analysis/scev.rs`
  - Add derived affine-expression queries for scalar rvalues and simple single-definition locals.
- `src/mir/analysis/loop_access.rs`
  - Store program order and normalized loop-address expressions.
- `src/mir/analysis/dependence.rs`
  - Add conservative proof taxonomy and integer-affine GCD/SIV no-intersection proofs.
- `src/mir/passes/loop/address_strength_reduction.rs`
  - Thread `LoopAccessAnalysis` into the optimization path and expose strict pass stats.
- `src/mir/passes/loop/address_strength_reduction/candidate.rs`
  - Build candidates from normalized loop-address facts.
- `src/mir/passes/loop/address_strength_reduction/legality.rs`
  - Centralize legality rejection reasons for affine-address candidates.
- `src/mir/passes/loop/address_strength_reduction/profitability.rs`
  - New profitability gate for address candidates.
- `src/mir/passes/loop/address_strength_reduction/rewrite.rs`
  - Reuse existing rewrite machinery, with comments documenting the recurrence invariant.
- `tests/mir_analysis.rs`
  - Unit tests for loop-address normalization, SCEV derived affine queries, and dependence proofs.
- `tests/mir_passes.rs`
  - Pass-level tests for stats naming and conservative LSR behavior.
- `docs/optimization-pipeline.md`
  - Describe Route A and Route C as current strict optimization infrastructure.
- `docs/compiler-architecture.md`
  - Update analysis-layer and MIR O1 descriptions if the public architecture text currently omits the new shared loop-address analysis.

## Commit Plan

Use these commit boundaries:

1. `perf: record loop strictification baseline`
2. `feat(mir): add normalized loop address facts`
3. `feat(mir): expose derived affine scev queries`
4. `refactor(mir): drive loop strength reduction from loop accesses`
5. `feat(mir): add strict loop address profitability gates`
6. `feat(mir): strengthen affine dependence proofs`
7. `docs: document strict loop optimization route`

If a task only collects measurement output and no file changes are needed, skip that commit and mention the artifact paths in the next commit body.

## Task 1: Capture Baseline Evidence

- [ ] Run:

```sh
git status --short --branch
cargo fmt --check
cargo test
```

Expected output:

- `git status` shows the current branch and any dirty files. Do not continue over unrelated dirty files.
- `cargo fmt --check` exits 0.
- `cargo test` exits 0.

- [ ] Run the functional and performance baseline commands from the Optimization Admission Report.

- [ ] Generate the four assembly/stat artifacts:

```sh
mkdir -p temp_result/loop-strict-asm-baseline
target/debug/compiler Test_Cases/performance/01_mm2.sy -S -o temp_result/loop-strict-asm-baseline/01_mm2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-baseline/01_mm2.stats
target/debug/compiler Test_Cases/performance/many_mat_cal-2.sy -S -o temp_result/loop-strict-asm-baseline/many_mat_cal-2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-baseline/many_mat_cal-2.stats
target/debug/compiler Test_Cases/performance/conv2d-1.sy -S -o temp_result/loop-strict-asm-baseline/conv2d-1.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-baseline/conv2d-1.stats
target/debug/compiler Test_Cases/performance/transpose2.sy -S -o temp_result/loop-strict-asm-baseline/transpose2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-baseline/transpose2.stats
```

- [ ] Inspect the stats:

```sh
rg "LoopStrengthReduce|loop_accesses_seen|candidates_applied|rejected_" temp_result/loop-strict-asm-baseline/*.stats
```

Expected output:

- `01_mm2.stats`, `many_mat_cal-2.stats`, `conv2d-1.stats`, and `transpose2.stats` contain `LoopStrengthReduce` counters.

- [ ] Inspect hot assembly:

```sh
rg -n "la |slli|add |addi|lw|sw|flw|fsw" temp_result/loop-strict-asm-baseline/01_mm2.s
rg -n "la |slli|add |addi|lw|sw|flw|fsw" temp_result/loop-strict-asm-baseline/many_mat_cal-2.s
```

Expected evidence:

- The selected files show repeated address-materialization instructions inside hot loops. Record the exact snippets in the final implementation notes.

## Task 2: Add Normalized Loop Address Facts

Purpose: create one shared address expression shape for LoopAccess, LoopStrengthReduce, and DependenceAnalysis. This prevents each pass from reinterpreting `Place::Index` independently.

Files:

- `src/mir/analysis/loop_address.rs`
- `src/mir/analysis/lib.rs`
- `src/mir/analysis/affine.rs`
- `tests/mir_analysis.rs`

- [ ] Add `src/mir/analysis/loop_address.rs`:

```rust
use crate::mir::analysis::affine::AffineExpr;
use crate::mir::{LocalId, MemoryBase, Place};

/// Normalized address expression for one memory access in a loop.
///
/// The offset is expressed in MIR element-index units, matching the existing
/// `Place::Index` lowering contract. Consumers multiply by byte width only
/// when they lower to LIR or machine addresses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopAddressExpr {
    pub base: Place,
    pub memory_base: Option<MemoryBase>,
    pub offset: AffineExpr,
    pub element_size: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleIvStride {
    pub local: LocalId,
    pub coeff: i64,
    pub constant: i64,
}

impl LoopAddressExpr {
    pub fn single_iv_stride(&self) -> Option<SingleIvStride> {
        if self.offset.overflowed() {
            return None;
        }
        let mut locals = self.offset.locals();
        let local = locals.next()?;
        if locals.next().is_some() {
            return None;
        }
        let coeff = self.offset.coeff(local);
        if coeff == 0 {
            return None;
        }
        Some(SingleIvStride {
            local,
            coeff,
            constant: self.offset.constant,
        })
    }

    pub fn constant_offset(&self) -> Option<i64> {
        if self.offset.overflowed() {
            return None;
        }
        self.offset.constant_value()
    }
}
```

- [ ] Extend `AffineExpr` only with methods needed by the new code. Do not expose mutable internals.

Expected additions:

```rust
impl AffineExpr {
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    pub fn gcd_of_coefficients(&self) -> i64 {
        self.terms
            .values()
            .copied()
            .map(i64::abs)
            .fold(0, gcd_i64)
    }
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.abs()
}
```

- [ ] Export the module:

```rust
pub mod loop_address;
```

- [ ] Add focused tests in `tests/mir_analysis.rs`:

```rust
#[test]
fn loop_address_reports_single_iv_stride() {
    let local = LocalId(7);
    let address = LoopAddressExpr {
        base: Place::Local(LocalId(1)),
        memory_base: None,
        offset: AffineExpr::term(local, 4).add(&AffineExpr::constant(3)),
        element_size: 4,
    };

    assert_eq!(
        address.single_iv_stride(),
        Some(SingleIvStride {
            local,
            coeff: 4,
            constant: 3,
        })
    );
}

#[test]
fn loop_address_rejects_multi_iv_stride() {
    let address = LoopAddressExpr {
        base: Place::Local(LocalId(1)),
        memory_base: None,
        offset: AffineExpr::term(LocalId(7), 4).add(&AffineExpr::term(LocalId(8), 1)),
        element_size: 4,
    };

    assert_eq!(address.single_iv_stride(), None);
}
```

- [ ] Run:

```sh
cargo fmt --check
cargo test loop_address
cargo test affine
```

Expected output:

- The new loop-address and affine tests pass.

- [ ] Commit:

```sh
git add src/mir/analysis/loop_address.rs src/mir/analysis/lib.rs src/mir/analysis/affine.rs tests/mir_analysis.rs
git commit -m "feat(mir): add normalized loop address facts"
```

## Task 3: Store Normalized Addresses In LoopAccess

Purpose: make the existing `LoopAccessAnalysis` the source of address facts instead of leaving LSR to rediscover them from scratch.

Files:

- `src/mir/analysis/loop_access.rs`
- `tests/mir_analysis.rs`

- [ ] Extend `LoopAccess`:

```rust
use crate::mir::analysis::loop_address::LoopAddressExpr;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopAccess {
    pub kind: LoopAccessKind,
    pub loop_header: BasicBlockId,
    pub block: BasicBlockId,
    pub order: usize,
    pub base: Place,
    pub memory_base: Option<MemoryBase>,
    pub offset: Option<AffineExpr>,
    pub address: Option<LoopAddressExpr>,
    pub element_size: i64,
}
```

- [ ] Set `order` from the statement index during access collection. The order must be stable within a function traversal.

- [ ] When `collect_place_access` obtains a non-overflowed affine offset, populate `address`:

```rust
let address = offset.clone().map(|offset| LoopAddressExpr {
    base: base.clone(),
    memory_base,
    offset,
    element_size,
});
```

- [ ] Keep the existing `base`, `memory_base`, `offset`, and `element_size` fields for current callers. Do not break `DependenceAnalysis` in this task.

- [ ] Add tests:

```rust
#[test]
fn loop_access_records_normalized_address_and_order() {
    let function = indexed_loop_function();
    let cfg = CfgInfo::new(&function);
    let dom = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &dom);
    let alias = AliasFacts::new(&function);
    let scev = ScevAnalysis::new(&function, &cfg, &loops);
    let accesses = LoopAccessAnalysis::new(&function, &loops, &scev, &alias);

    let indexed = accesses
        .accesses()
        .iter()
        .find(|access| access.address.is_some())
        .expect("indexed access should have normalized address");

    assert!(indexed.order > 0);
    assert_eq!(indexed.address.as_ref().unwrap().element_size, indexed.element_size);
}
```

- [ ] Run:

```sh
cargo fmt --check
cargo test loop_access
cargo test dependence
```

Expected output:

- Existing dependence tests still pass through the old fields.
- New loop access test proves normalized facts are carried by the analysis.

- [ ] Commit:

```sh
git add src/mir/analysis/loop_access.rs tests/mir_analysis.rs
git commit -m "feat(mir): attach normalized addresses to loop accesses"
```

## Task 4: Expose Derived Affine SCEV Queries

Purpose: let SCEV answer simple derived-address questions, such as `i * stride + j + const`, without requiring every pass to rebuild expression logic.

Files:

- `src/mir/analysis/scev.rs`
- `tests/mir_analysis.rs`

- [ ] Add a private derived-expression table to `ScevAnalysis`:

```rust
#[derive(Debug, Clone)]
pub struct ScevAnalysis {
    add_recs: BTreeMap<(u32, u32), ScevAddRec>,
    affine_defs: BTreeMap<(u32, u32), AffineExpr>,
}
```

Key invariant:

- The key is `(loop_header.0, local.0)`.
- Only single-definition, side-effect-free scalar definitions are inserted.
- Loads, calls, stores, `Place::Index` lvalues, and expressions with overflow are rejected.

- [ ] Add helper methods:

```rust
impl ScevAnalysis {
    pub fn affine_for_local(&self, loop_header: BasicBlockId, local: LocalId) -> Option<AffineExpr> {
        self.affine_defs
            .get(&(loop_header.0, local.0))
            .cloned()
            .or_else(|| self.add_rec_for_local(loop_header, local).map(|_| AffineExpr::term(local, 1)))
    }

    pub fn affine_for_operand(&self, loop_header: BasicBlockId, operand: &Operand) -> Option<AffineExpr> {
        match operand {
            Operand::Constant(Constant::Int(value)) => Some(AffineExpr::constant(i64::from(*value))),
            Operand::Local(local) => self.affine_for_local(loop_header, *local),
            _ => None,
        }
    }
}
```

The exact enum names must follow the existing MIR definitions in `src/mir/`. Preserve current public methods that existing tests use.

- [ ] Implement derived definition collection in `ScevAnalysis::new`. Build definitions only after basic IV addrecs are known, then iterate to a small fixed point.

Required fixed-point rules:

- Constant integer.
- Local operand with known affine expression.
- Add/sub between known affine expressions.
- Multiply by integer constant on either side.
- Casts only when the existing MIR type guarantees the same i32 value domain. If that guarantee is not encoded, reject casts.

Rejection rules:

- Any load, call, store, comparison, float operation, division, remainder, shift, or overflowing arithmetic.
- More than four fixed-point rounds per function. Keep compile-time bounded.

- [ ] Add tests:

```rust
#[test]
fn scalar_evolution_exposes_derived_affine_local() {
    let function = affine_index_loop_function();
    let cfg = CfgInfo::new(&function);
    let dom = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &dom);
    let scev = ScevAnalysis::new(&function, &cfg, &loops);

    let expr = scev
        .affine_for_local(BasicBlockId(1), LocalId(12))
        .expect("derived affine local should be recognized");

    assert_eq!(expr.coeff(LocalId(3)), 1024);
    assert_eq!(expr.coeff(LocalId(4)), 1);
}
```

Use existing test builders where possible. If a new builder is needed, place it next to the current MIR analysis test builders and name it after the shape it constructs, for example `affine_index_loop_function`.

- [ ] Run:

```sh
cargo fmt --check
cargo test scalar_evolution
cargo test loop_access
```

Expected output:

- SCEV tests prove derived integer affine expressions.
- LoopAccess tests still pass and can see the richer SCEV facts.

- [ ] Commit:

```sh
git add src/mir/analysis/scev.rs tests/mir_analysis.rs
git commit -m "feat(mir): expose derived affine scev queries"
```

## Task 5: Add LSR Legality And Profitability Gates

Purpose: make the admission logic explicit before routing more candidates into LoopStrengthReduce.

Files:

- `src/mir/passes/loop/address_strength_reduction/legality.rs`
- `src/mir/passes/loop/address_strength_reduction/profitability.rs`
- `src/mir/passes/loop/address_strength_reduction.rs`
- `tests/mir_passes.rs`

- [ ] Add `profitability.rs`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProfitabilityReject {
    SingleUse,
    ZeroStride,
    SetupCostTooHigh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Profitability {
    pub saved_loop_ops: usize,
    pub setup_ops: usize,
    pub latch_ops: usize,
}

impl Profitability {
    pub(super) fn is_profitable(self) -> bool {
        self.saved_loop_ops > self.setup_ops + self.latch_ops
    }
}
```

- [ ] Add a small estimator:

```rust
pub(super) fn estimate_address_candidate(use_count: usize, stride_coeff: i64) -> Result<Profitability, ProfitabilityReject> {
    if use_count <= 1 {
        return Err(ProfitabilityReject::SingleUse);
    }
    if stride_coeff == 0 {
        return Err(ProfitabilityReject::ZeroStride);
    }
    let saved_loop_ops = use_count.saturating_mul(2);
    let setup_ops = 2;
    let latch_ops = 1;
    let profitability = Profitability {
        saved_loop_ops,
        setup_ops,
        latch_ops,
    };
    if profitability.is_profitable() {
        Ok(profitability)
    } else {
        Err(ProfitabilityReject::SetupCostTooHigh)
    }
}
```

This estimator is deliberately conservative and tied to operations that the current rewrite actually removes.

- [ ] Add `legality.rs` rejection reasons for address-access candidates:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AddressCandidateReject {
    UnknownAddress,
    OverflowedOffset,
    MultiIvOffset,
    MissingInduction,
    NotInnermost,
    UnsupportedLatch,
    HasCall,
}
```

- [ ] Thread these modules into `address_strength_reduction.rs`:

```rust
mod legality;
mod profitability;
```

- [ ] Add pass stats for each rejection:

```rust
stats.inc("access_candidates_seen", 1);
stats.inc("rejected_unknown_address", 1);
stats.inc("rejected_multi_iv_offset", 1);
stats.inc("rejected_overflowed_address", 1);
stats.inc("rejected_not_profitable", 1);
stats.inc("access_candidates_profitable", 1);
```

Keep existing stat names stable. Add new stats without renaming old ones.

- [ ] Add tests for the estimator in the module or `tests/mir_passes.rs`:

```rust
#[test]
fn address_candidate_profitability_rejects_single_use() {
    assert_eq!(
        estimate_address_candidate(1, 4),
        Err(ProfitabilityReject::SingleUse)
    );
}

#[test]
fn address_candidate_profitability_accepts_reused_stride() {
    let result = estimate_address_candidate(3, 4).expect("three uses should cover setup");
    assert!(result.is_profitable());
}
```

- [ ] Add a `// PERF:` comment at the decision site:

```rust
// PERF: This admits only candidates where a loop-carried address recurrence
// replaces repeated per-iteration index arithmetic. The estimate counts the
// setup/latch instructions introduced by the rewrite and rejects single-use
// addresses that would only lengthen live ranges.
```

- [ ] Run:

```sh
cargo fmt --check
cargo test address_candidate_profitability
cargo test loop_optimizer_uses_llvm_style_pass_names
```

Expected output:

- Profitability tests pass.
- Existing pass-name tests still pass.

- [ ] Commit:

```sh
git add src/mir/passes/loop/address_strength_reduction.rs src/mir/passes/loop/address_strength_reduction/legality.rs src/mir/passes/loop/address_strength_reduction/profitability.rs tests/mir_passes.rs
git commit -m "feat(mir): add strict loop address profitability gates"
```

## Task 6: Drive LoopStrengthReduce From LoopAccess

Purpose: make Route A real by feeding normalized loop-access facts into the existing rewrite path.

Files:

- `src/mir/passes/loop/address_strength_reduction.rs`
- `src/mir/passes/loop/address_strength_reduction/candidate.rs`
- `src/mir/passes/loop/address_strength_reduction/rewrite.rs`
- `tests/mir_passes.rs`

- [ ] Change `LoopStrengthReduce::optimize_function_with_analyses` to pass `loop_access` into the loop optimizer:

```rust
self.optimize_loop(
    function,
    cfg,
    scev,
    loop_access,
    loop_info,
    loop_ref,
    &def_counts,
    stats,
)
```

- [ ] Add a candidate constructor that consumes `LoopAccess`:

```rust
pub(super) fn candidates_from_loop_accesses(
    loop_header: BasicBlockId,
    accesses: &[LoopAccess],
    inductions: &BTreeMap<LocalId, InductionInfo>,
) -> Vec<AddressCandidate> {
    accesses
        .iter()
        .filter(|access| access.loop_header == loop_header)
        .filter_map(|access| {
            let address = access.address.as_ref()?;
            let stride = address.single_iv_stride()?;
            let induction = inductions.get(&stride.local)?;
            AddressCandidate::from_loop_access(access, address, stride, induction)
        })
        .collect()
}
```

Use existing `AddressCandidate` fields where possible. Add fields only when they encode a necessary invariant used by rewrite or profitability.

- [ ] Merge access-derived candidates with existing expression-derived candidates by structural key:

```rust
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CandidateKey {
    base: Place,
    iv: LocalId,
    coeff: i64,
    constant: i64,
    element_size: i64,
}
```

The merge must preserve deterministic ordering. Do not let candidate order depend on hash-map iteration.

- [ ] At the rewrite site, add a `// PERF:` comment with the exact recurrence invariant:

```rust
// PERF: The rewritten recurrence is legal because LoopAccess normalized the
// address as base + coeff * iv + constant, SCEV proved `iv` is the loop
// induction updated by the supported latch, and the preheader initializes the
// recurrence to the original address at the first executed iteration.
```

- [ ] Keep the existing innermost-loop, preheader, latch, call, and reentry gates. Route A broadens candidate discovery, not loop-shape legality.

- [ ] Add pass tests:

```rust
#[test]
fn loop_strength_reduce_reports_loop_access_candidates() {
    let source = r#"
int a[1024];
int main() {
  int i = 0;
  int s = 0;
  while (i < 1024) {
    s = s + a[i];
    i = i + 1;
  }
  return s;
}
"#;
    let result = compile_source_with_pass_stats(source, "LoopStrengthReduce");
    assert!(result.stat("loop_accesses_seen") > 0);
    assert!(result.stat("access_candidates_seen") > 0);
}
```

Use existing test helpers in `tests/mir_passes.rs`. If the exact helper does not exist, add a small helper that compiles the source through the normal MIR O1 path and returns pass stats. Do not introduce a second compiler pipeline.

- [ ] Run:

```sh
cargo fmt --check
cargo test loop_strength_reduce
target/debug/compiler Test_Cases/performance/01_mm2.sy -S -o temp_result/loop-strict-current/01_mm2.s -O1 --print-pass-stats 2> temp_result/loop-strict-current/01_mm2.stats
target/debug/compiler Test_Cases/performance/many_mat_cal-2.sy -S -o temp_result/loop-strict-current/many_mat_cal-2.s -O1 --print-pass-stats 2> temp_result/loop-strict-current/many_mat_cal-2.stats
rg "access_candidates_seen|access_candidates_profitable|candidates_applied|rejected_" temp_result/loop-strict-current/*.stats
```

Expected output:

- New access candidate stats appear.
- Existing `candidates_applied` does not drop on `01_mm2` or `many_mat_cal-2`.
- Assembly generation succeeds for both representative cases.

- [ ] Commit:

```sh
git add src/mir/passes/loop/address_strength_reduction.rs src/mir/passes/loop/address_strength_reduction/candidate.rs src/mir/passes/loop/address_strength_reduction/rewrite.rs tests/mir_passes.rs
git commit -m "refactor(mir): drive loop strength reduction from loop accesses"
```

## Task 7: Validate Route A On Multi-Loop Assembly

Purpose: confirm the optimization reaches RV64GC assembly, not only MIR stats.

Files:

- No source files unless Task 6 exposes a correctness bug.

- [ ] Generate post-patch assembly:

```sh
mkdir -p temp_result/loop-strict-asm-route-a
target/debug/compiler Test_Cases/performance/01_mm2.sy -S -o temp_result/loop-strict-asm-route-a/01_mm2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-route-a/01_mm2.stats
target/debug/compiler Test_Cases/performance/many_mat_cal-2.sy -S -o temp_result/loop-strict-asm-route-a/many_mat_cal-2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-route-a/many_mat_cal-2.stats
target/debug/compiler Test_Cases/performance/conv2d-1.sy -S -o temp_result/loop-strict-asm-route-a/conv2d-1.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-route-a/conv2d-1.stats
target/debug/compiler Test_Cases/performance/transpose2.sy -S -o temp_result/loop-strict-asm-route-a/transpose2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-route-a/transpose2.stats
```

- [ ] Compare stats:

```sh
rg "LoopStrengthReduce|loop_accesses_seen|access_candidates_seen|access_candidates_profitable|candidates_applied|rejected_" temp_result/loop-strict-asm-baseline/*.stats temp_result/loop-strict-asm-route-a/*.stats
```

- [ ] Compare representative instruction mix:

```sh
printf "baseline 01_mm2\n"
rg -c "la |slli|mul|add |addi|lw|sw|flw|fsw" temp_result/loop-strict-asm-baseline/01_mm2.s
printf "route-a 01_mm2\n"
rg -c "la |slli|mul|add |addi|lw|sw|flw|fsw" temp_result/loop-strict-asm-route-a/01_mm2.s
printf "baseline many_mat_cal-2\n"
rg -c "la |slli|mul|add |addi|lw|sw|flw|fsw" temp_result/loop-strict-asm-baseline/many_mat_cal-2.s
printf "route-a many_mat_cal-2\n"
rg -c "la |slli|mul|add |addi|lw|sw|flw|fsw" temp_result/loop-strict-asm-route-a/many_mat_cal-2.s
```

Expected output:

- At least one selected multi-loop case shows more admitted access candidates or fewer repeated address-materialization instructions.
- If no selected case changes, stop and inspect why. Do not proceed to dependence work while Route A is unproven.

## Task 8: Strengthen Dependence Decision Taxonomy

Purpose: make Route C strict enough for subsequent loop transforms without enabling those transforms now.

Files:

- `src/mir/analysis/dependence.rs`
- `tests/mir_analysis.rs`

- [ ] Replace the current flat reorderable result with a proof-carrying decision:

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DependenceDecision {
    Independent(DependenceProof),
    Rejected(DependenceReject),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DependenceProof {
    ReadOnly,
    DistinctPreciseBase,
    DistinctConstantOffset,
    GcdNoIntersection,
}
```

If existing callers expect `DependenceDecision::Reorderable`, update them in the same commit. Keep the public method name stable if it is already used by tests or diagnostics.

- [ ] Expand rejection reasons:

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DependenceReject {
    DifferentLoops,
    UnknownBase,
    UnknownOffset,
    OffsetOverflow,
    SameConstantOffset,
    SymbolicWriteOverlap,
    GcdMayIntersect,
}
```

- [ ] Preserve existing conservative behavior:

```rust
match (&lhs.kind, &rhs.kind) {
    (LoopAccessKind::Read, LoopAccessKind::Read) => {
        return DependenceDecision::Independent(DependenceProof::ReadOnly);
    }
    _ => {}
}
```

- [ ] Add tests that update old expectations:

```rust
#[test]
fn dependence_read_read_is_independent_with_proof() {
    let decision = dependence_for_pair(read_access(), read_access());
    assert_eq!(
        decision,
        DependenceDecision::Independent(DependenceProof::ReadOnly)
    );
}

#[test]
fn dependence_symbolic_write_overlap_stays_rejected() {
    let decision = dependence_for_pair(symbolic_write_access(), symbolic_read_access());
    assert_eq!(
        decision,
        DependenceDecision::Rejected(DependenceReject::SymbolicWriteOverlap)
    );
}
```

- [ ] Run:

```sh
cargo fmt --check
cargo test dependence
cargo test loop_access
```

Expected output:

- All dependence tests pass with proof-carrying results.
- No loop transform behavior changes in this task.

- [ ] Commit:

```sh
git add src/mir/analysis/dependence.rs tests/mir_analysis.rs
git commit -m "feat(mir): add proof-carrying dependence decisions"
```

## Task 9: Add Conservative GCD/SIV Affine Dependence Proofs

Purpose: reject impossible symbolic intersections from integer-affine math. This is the first strict Route C improvement and a prerequisite for subsequent interchange/tiling admission.

Files:

- `src/mir/analysis/dependence.rs`
- `tests/mir_analysis.rs`

- [ ] Add a helper that proves no integer solution exists for two affine offsets:

```rust
fn prove_gcd_no_intersection(lhs: &AffineExpr, rhs: &AffineExpr) -> bool {
    let diff = lhs.sub(rhs);
    if diff.overflowed() {
        return false;
    }
    let gcd = diff.gcd_of_coefficients();
    if gcd == 0 {
        return diff.constant != 0;
    }
    diff.constant.rem_euclid(gcd) != 0
}
```

Invariant:

- If `gcd(coefficients)` does not divide the constant delta, the Diophantine equation has no integer solution, so the two access offsets cannot name the same element.
- If the divisibility test is inconclusive, reject. Do not infer safety from loop bounds in this task.

- [ ] Apply the proof only after base and element-size compatibility are known:

```rust
if same_memory_base(lhs, rhs) && lhs.element_size == rhs.element_size {
    if let (Some(lhs_offset), Some(rhs_offset)) = (&lhs.offset, &rhs.offset) {
        if prove_gcd_no_intersection(lhs_offset, rhs_offset) {
            return DependenceDecision::Independent(DependenceProof::GcdNoIntersection);
        }
        return DependenceDecision::Rejected(DependenceReject::GcdMayIntersect);
    }
}
```

- [ ] Add tests:

```rust
#[test]
fn dependence_gcd_proves_even_odd_offsets_independent() {
    let lhs = access_with_offset(AffineExpr::term(LocalId(1), 2));
    let rhs = access_with_offset(AffineExpr::term(LocalId(2), 2).add(&AffineExpr::constant(1)));

    assert_eq!(
        dependence_for_pair(lhs, rhs),
        DependenceDecision::Independent(DependenceProof::GcdNoIntersection)
    );
}

#[test]
fn dependence_gcd_rejects_may_intersect_offsets() {
    let lhs = access_with_offset(AffineExpr::term(LocalId(1), 1));
    let rhs = access_with_offset(AffineExpr::term(LocalId(2), 1).add(&AffineExpr::constant(1)));

    assert_eq!(
        dependence_for_pair(lhs, rhs),
        DependenceDecision::Rejected(DependenceReject::GcdMayIntersect)
    );
}
```

- [ ] Add a comment above the proof:

```rust
// The GCD test is a no-intersection proof for integer affine offsets. It is
// intentionally one-sided: divisibility means "may intersect", not "does
// intersect", because this analysis does not yet use loop bounds or direction
// vectors.
```

- [ ] Run:

```sh
cargo fmt --check
cargo test dependence_gcd
cargo test mir_analysis
```

Expected output:

- GCD tests pass.
- Existing symbolic-overlap rejection tests continue to pass.

- [ ] Commit:

```sh
git add src/mir/analysis/dependence.rs tests/mir_analysis.rs
git commit -m "feat(mir): prove affine dependence misses with gcd"
```

## Task 10: Document The Strict Route

Purpose: make the current architecture source of truth match the code and remove ambiguous optimization naming.

Files:

- `docs/optimization-pipeline.md`
- `docs/compiler-architecture.md`

- [ ] Update the MIR optimization section to use LLVM-style names consistently:

Preferred names:

- `LoopStrengthReduce`
- `ScalarEvolution`
- `LoopAccessAnalysis`
- `DependenceAnalysis`
- `LoopSimplify`
- `MemoryAccessAnalysis` only if an existing module has that exact role.

Avoid:

- `*-lite`
- `demo`
- `simple`
- `toy`
- `temporary`
- benchmark names as pass names

- [ ] Add the current strict route:

```text
Route A: LoopStrengthReduce consumes ScalarEvolution and LoopAccessAnalysis
facts. The pass may create address recurrences only when the loop-shape gates,
single-IV affine address proof, and profitability gate all accept.

Route C: DependenceAnalysis returns proof-carrying independent decisions or
explicit conservative rejections. GCD no-intersection is one-sided and never
enables memory reordering by itself in the current pipeline.
```

- [ ] Update any docs that still describe the completed foundation work as planned future work.

- [ ] Run:

```sh
rg -n "lite|demo|toy|temporary|SCEV-lite|MemorySSA-lite" docs src/mir src/codegen/riscv
cargo fmt --check
cargo test
```

Expected output:

- Any remaining `lite` wording is either historical text that is explicitly labeled as old terminology or is replaced.
- Rust checks pass.

- [ ] Commit:

```sh
git add docs/optimization-pipeline.md docs/compiler-architecture.md
git commit -m "docs: document strict loop optimization route"
```

## Task 11: Final Functional And Performance Validation

Purpose: prove the complete plan is correct and has asm-level performance evidence.

- [ ] Run full validation:

```sh
cargo fmt --check
cargo test
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/loop-strict-functional-final
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/loop-strict-hfunctional-final
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/loop-strict-performance-final
```

- [ ] Compute geomeans:

```sh
awk 'BEGIN{FS="\t"} NR>1 && $1 ~ /^(01_mm|matmul|many_mat_cal|conv2d|transpose)/ && $7+0>0 {n++; s+=log($7)} END{printf("MULTILOOP_O3_GMEAN %.9f n=%d\n", exp(s/n), n)}' temp_result/loop-strict-performance-final/gcc-O3/summary.tsv
awk 'BEGIN{FS="\t"} NR>1 && $1 ~ /^(01_mm|matmul|many_mat_cal|conv2d|transpose)/ && $7+0>0 {n++; s+=log($7)} END{printf("MULTILOOP_O2_GMEAN %.9f n=%d\n", exp(s/n), n)}' temp_result/loop-strict-performance-final/gcc-O2/summary.tsv
awk 'BEGIN{FS="\t"} NR>1 && $7+0>0 {n++; s+=log($7)} END{printf("FULL_O3_GMEAN %.9f n=%d\n", exp(s/n), n)}' temp_result/loop-strict-performance-final/gcc-O3/summary.tsv
awk 'BEGIN{FS="\t"} NR>1 && $7+0>0 {n++; s+=log($7)} END{printf("FULL_O2_GMEAN %.9f n=%d\n", exp(s/n), n)}' temp_result/loop-strict-performance-final/gcc-O2/summary.tsv
```

- [ ] Generate final assembly for the same four cases:

```sh
mkdir -p temp_result/loop-strict-asm-final
target/debug/compiler Test_Cases/performance/01_mm2.sy -S -o temp_result/loop-strict-asm-final/01_mm2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-final/01_mm2.stats
target/debug/compiler Test_Cases/performance/many_mat_cal-2.sy -S -o temp_result/loop-strict-asm-final/many_mat_cal-2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-final/many_mat_cal-2.stats
target/debug/compiler Test_Cases/performance/conv2d-1.sy -S -o temp_result/loop-strict-asm-final/conv2d-1.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-final/conv2d-1.stats
target/debug/compiler Test_Cases/performance/transpose2.sy -S -o temp_result/loop-strict-asm-final/transpose2.s -O1 --print-pass-stats 2> temp_result/loop-strict-asm-final/transpose2.stats
```

- [ ] Compare stats and instruction mix:

```sh
rg "LoopStrengthReduce|loop_accesses_seen|access_candidates_seen|access_candidates_profitable|candidates_applied|rejected_" temp_result/loop-strict-asm-baseline/*.stats temp_result/loop-strict-asm-final/*.stats
rg -c "la |slli|mul|add |addi|lw|sw|flw|fsw" temp_result/loop-strict-asm-baseline/*.s temp_result/loop-strict-asm-final/*.s
```

Expected final evidence:

- Functional and h-functional Docker suites pass.
- Full performance suite completes.
- Multi-loop geomean is reported and does not regress beyond noise.
- LSR stats show access-candidate accounting.
- At least one selected multi-loop asm artifact shows reduced repeated address computation or a justified rejection reason explaining why the optimization did not fire.

- [ ] Show final diff and status:

```sh
git diff --stat
git status --short --branch
```

## Review Checklist

Before final response:

- [ ] Every new optimization comment explains a real invariant or cost model.
- [ ] No source-name, function-name, file-name, benchmark-name, or sample-specific trigger was added.
- [ ] No new public behavior changes are untested.
- [ ] No panic-style macro or unimplemented marker was added to library/compiler code.
- [ ] No new crate or workspace member was added.
- [ ] Pass names remain stable and LLVM-style.
- [ ] Route A has asm-level evidence.
- [ ] Route C is proof-only and does not enable loop reordering in this plan.
- [ ] Final answer includes changed files, validation commands/results, remaining risk, and git status.
