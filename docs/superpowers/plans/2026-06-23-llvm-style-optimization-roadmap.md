# LLVM-Style Optimization Roadmap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace ad hoc optimization naming and ordering with an LLVM-style phase model, then build the analysis-first route required for aggressive multi-loop optimization.

**Architecture:** Keep behavior stable while introducing canonical pass names, compatibility aliases for existing debug scripts, and a phase-structured MIR optimization pipeline. Add loop and memory analyses before enabling transforms that reorder or strengthen loops; each transform must be gated by algebraic, alias, dependence, and target-cost invariants. Future Presburger and RVV work is reserved behind analysis interfaces and must not generate contest-forbidden code paths.

**Tech Stack:** Rust 1.85, existing StarLight MIR/SSA/LIR/RV64GC backend, current pass manager and analysis manager, `cargo test`, `scripts/docker-test.sh`, `scripts/docker-hotspot-suite.sh`, and `scripts/bench-hotspots.sh`.

---

## Scope Check

This plan covers the optimization route, naming cleanup, and the first analysis foundation needed for multi-loop performance work. It deliberately avoids landing `LoopTiling`, Presburger solving, bitfold idiom replacement, or RVV code generation in the same patch series. Those become separate plans after `LoopNestAnalysis`, `ScalarEvolution`, `LoopAccessAnalysis`, and `DependenceAnalysis` can reject unsafe cases with clear counters.

Current worktree note: `src/mir/passes/loop_group.rs` is already modified before this plan. Before executing any task that touches that file, inspect the current content and keep the user change unless the user explicitly asks for a different change.

## Optimization Admission Report

1. **Target metric:** Primary metric is `Test_Cases/performance` runtime score on BOOM v3 or the closest available contest runner. Local iteration metrics are static assembly mix and Docker/QEMU benchmark scores for performance-only cases.
2. **Baseline command and result:** Before Task 4 or any behavior-changing optimization, run:

```sh
cargo fmt --check
cargo test
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/llvm-route-functional-baseline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/llvm-route-hfunctional-baseline
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/llvm-route-performance-baseline
scripts/bench-hotspots.sh --limit 0 temp_result/llvm-route-performance-baseline/summary.tsv
```

Expected: format and unit tests pass, functional suites pass, benchmark summary exists, and `bench-hotspots` prints static mix rows.

3. **Hot-path evidence:** Existing pass stats show multi-loop and array-heavy cases reject many loops due to missing loop-nest and affine access facts. Earlier measurements showed `many_mat_cal`, `conv2d`, `01_mm`, `transpose`, and `sort` are the priority families; performance validation must stay inside `Test_Cases/performance` unless a task is explicitly checking functional correctness.
4. **Cost model:** Prefer changes that reduce loop address arithmetic, loads, stores, calls, branches, division/remainder, spill/reload traffic, or hot-path dependency height. Static instruction count alone is not sufficient.
5. **Expected upper bound:** Naming and phase cleanup should be performance-neutral. Analysis-only tasks should be performance-neutral. The first behavior-changing loop-strength-reduction migration should reduce static address arithmetic on matrix/transpose/sort families but must be aborted if it increases geometric runtime beyond noise.
6. **Correctness risks:** Unsafe risks are alias mistakes, loop-carried dependence mistakes, signed arithmetic rewrites, floating-point reassociation, and source-name or benchmark-name matching. Every transform needs a `// PERF:` comment when the performance rationale is non-obvious and a proof comment when legality depends on an invariant.
7. **Benchmark protocol:** For each behavior-changing task, run unit tests, compile representative performance cases to assembly, compare `bench-hotspots` static mix before/after, then run the Docker functional suites. Run the full performance bench only after the smaller signal is positive.
8. **Abort condition:** Abort or revert the current task if functional correctness regresses, if a transform cannot state its invariant without source-name assumptions, or if static mix and runtime both fail to improve on the targeted performance family.

## File Structure

- Modify `src/mir/passes/framework.rs` to add canonical pass metadata and legacy-name matching.
- Modify `src/mir/pass_manager.rs` to use pass metadata for `--dump-before`, `--dump-after`, pass timing, and stats matching.
- Modify `src/mir/passes/pipeline.rs` to expose LLVM-style phase builders instead of a single long hand-written list.
- Modify `src/mir/passes/loop_group.rs` to become the loop optimizer phase after inspecting the current dirty file.
- Modify `src/mir/passes/licm.rs`, `src/mir/passes/loop/address_strength_reduction.rs`, `src/mir/passes/scalar_strength.rs`, and tests to use canonical optimization names.
- Create `src/mir/analysis/loop_nest.rs` for loop tree, loop depth, and perfect-nest queries.
- Create `src/mir/analysis/affine.rs` for integer affine expressions shared by scalar evolution and loop access.
- Modify `src/mir/analysis/scev.rs` to expose `ScalarEvolution`-style expression queries while preserving existing counted-loop add-rec behavior.
- Create `src/mir/analysis/loop_access.rs` for affine memory access summaries over `Place::Index`.
- Create `src/mir/analysis/dependence.rs` for conservative dependence checks used by loop transforms.
- Modify `src/mir/analysis/lib.rs` and `src/mir/pass_manager.rs` to cache the new analyses.
- Modify `tests/mir_analysis.rs` and `tests/mir_passes.rs` for focused analysis and naming tests.
- Update `docs/compiler-architecture.md` with the canonical optimization pipeline and naming rules.

## Naming Standard

Use LLVM-style concept names for public pass IDs, debug counters, and documentation:

| Area | Canonical names |
| --- | --- |
| Canonicalization | `simplify-cfg`, `loop-simplify`, `lcssa`, `indvars`, `instsimplify`, `instcombine` |
| Scalar | `sccp`, `gvn`, `dce`, `copy-propagation`, `sroa`, `mem2reg` |
| Memory | `memoryssa`, `dse`, `load-store-forwarding`, `loop-load-elimination` |
| Loop analysis | `loop-info`, `loop-nest`, `scalar-evolution`, `loop-accesses`, `dependence-analysis` |
| Loop transform | `licm`, `loop-reduce`, `loop-interchange`, `loop-unroll`, `loop-unroll-and-jam`, `loop-tiling`, `loop-idiom-recognize` |
| Machine | `machine-combiner`, `greedy-regalloc`, `machine-scheduler`, `machine-block-placement`, `branch-folder`, `peephole-opt` |
| Vector reserve | `loop-vectorize`, `slp-vectorizer`, `vplan` |

Do not introduce public names with implementation-maturity terms. If an implementation is partial, encode that in verifier limits, rejection counters, comments, and documentation of supported invariants.

## Task 1: Pass Metadata Compatibility

**Files:**
- Modify: `src/mir/passes/framework.rs`
- Modify: `src/mir/pass_manager.rs`
- Test: `src/mir/pass_manager.rs`

- [ ] **Step 1: Add a metadata test before changing implementation**

Append this unit-test module to `src/mir/pass_manager.rs`:

```rust
#[cfg(test)]
mod tests {
    use crate::mir::passes::framework::PassInfo;

    #[test]
    fn pass_info_matches_canonical_and_legacy_names() {
        let info = PassInfo::new("licm").with_legacy_names(&["loop-invariant-code-motion"]);

        assert!(info.matches("licm"));
        assert!(info.matches("loop-invariant-code-motion"));
        assert!(!info.matches("loop-reduce"));
    }
}
```

- [ ] **Step 2: Run the focused test and confirm it fails**

Run:

```sh
cargo test pass_info_matches_canonical_and_legacy_names
```

Expected: FAIL because `PassInfo::with_legacy_names` and `PassInfo::matches` do not exist.

- [ ] **Step 3: Extend pass metadata**

Change `PassInfo` in `src/mir/passes/framework.rs` to this shape:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassInfo {
    pub name: &'static str,
    pub disable_env: Option<&'static str>,
    pub legacy_names: &'static [&'static str],
}

impl PassInfo {
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            disable_env: None,
            legacy_names: &[],
        }
    }

    pub const fn disabled_by(name: &'static str, env: &'static str) -> Self {
        Self {
            name,
            disable_env: Some(env),
            legacy_names: &[],
        }
    }

    pub const fn with_legacy_names(mut self, legacy_names: &'static [&'static str]) -> Self {
        self.legacy_names = legacy_names;
        self
    }

    pub fn matches(self, pattern: &str) -> bool {
        self.name == pattern || self.legacy_names.contains(&pattern)
    }
}
```

- [ ] **Step 4: Route dump matching through metadata**

Update `pass_matches` in `src/mir/pass_manager.rs` to:

```rust
fn pass_matches(patterns: &[String], pass_info: PassInfo) -> bool {
    patterns
        .iter()
        .any(|pattern| pass_info.matches(pattern.as_str()))
}
```

- [ ] **Step 5: Verify**

Run:

```sh
cargo fmt --check
cargo test pass_info_matches_canonical_and_legacy_names
cargo test
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```sh
git add src/mir/passes/framework.rs src/mir/pass_manager.rs
git commit -m "refactor(mir): add canonical pass name metadata"
```

## Task 2: Canonical Pass Names

**Files:**
- Modify: `src/mir/passes/licm.rs`
- Modify: `src/mir/passes/loop/address_strength_reduction.rs`
- Modify: `src/mir/passes/scalar_strength.rs`
- Modify: `src/mir/passes/loop_group.rs`
- Modify: `tests/mir_passes.rs`

- [ ] **Step 1: Add a pass-name regression test**

Append this test to `tests/mir_passes.rs`:

```rust
#[test]
fn loop_optimizer_uses_llvm_style_pass_names() {
    use starlight_compiler::mir::passes::licm::LoopInvariantCodeMotion;
    use starlight_compiler::mir::passes::loop_address::LoopStrengthReduce;
    use starlight_compiler::mir::passes::loop_group::LoopOptimizerPipeline;
    use starlight_compiler::mir::passes::scalar_strength::IndVarSimplify;
    use starlight_compiler::mir::MirPass;

    assert_eq!(LoopOptimizerPipeline.info().name, "loop-optimizer");
    assert_eq!(LoopInvariantCodeMotion.info().name, "licm");
    assert!(LoopInvariantCodeMotion
        .info()
        .matches("loop-invariant-code-motion"));
    assert_eq!(LoopStrengthReduce.info().name, "loop-reduce");
    assert!(LoopStrengthReduce
        .info()
        .matches("address-strength-reduction"));
    assert_eq!(IndVarSimplify.info().name, "indvars");
    assert!(IndVarSimplify
        .info()
        .matches("scalar-strength-reduction"));
}
```

- [ ] **Step 2: Run the focused test and confirm it fails**

Run:

```sh
cargo test loop_optimizer_uses_llvm_style_pass_names
```

Expected: FAIL because the canonical structs and pass names have not been renamed.

- [ ] **Step 3: Rename the LICM pass type and pass ID**

In `src/mir/passes/licm.rs`, rename the public pass type to `LoopInvariantCodeMotion` and change the `info` method to:

```rust
impl MirPass for LoopInvariantCodeMotion {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("licm", "STARLIGHT_DISABLE_LICM")
            .with_legacy_names(&["loop-invariant-code-motion"])
    }
```

Update imports and call sites in `src/mir/passes/loop_group.rs` and `tests/mir_passes.rs` to use `LoopInvariantCodeMotion`.

- [ ] **Step 4: Rename address and scalar loop-strength passes**

In `src/mir/passes/loop/address_strength_reduction.rs`, rename the public pass type to `LoopStrengthReduce` and change the `info` method to:

```rust
impl MirPass for LoopStrengthReduce {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("loop-reduce", "STARLIGHT_DISABLE_LOOP_REDUCE")
            .with_legacy_names(&["address-strength-reduction"])
    }
```

In `src/mir/passes/scalar_strength.rs`, rename the public pass type to `IndVarSimplify` and change the `info` method to:

```rust
impl MirPass for IndVarSimplify {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("indvars", "STARLIGHT_DISABLE_INDVARS")
            .with_legacy_names(&["scalar-strength-reduction"])
    }
```

Update all imports in `src/mir/passes/loop_group.rs` and `tests/mir_passes.rs`.

- [ ] **Step 5: Rename the loop group**

In `src/mir/passes/loop_group.rs`, rename the public pass type to `LoopOptimizerPipeline` and change:

```rust
impl MirPass for LoopOptimizerPipeline {
    fn info(&self) -> PassInfo {
        PassInfo::new("loop-optimizer").with_legacy_names(&["loop-opt"])
    }
```

Keep the current round count and child ordering unless a test in this task proves a behavior regression.

- [ ] **Step 6: Verify old debug names still work**

Run:

```sh
cargo test loop_optimizer_uses_llvm_style_pass_names
cargo test
compiler Test_Cases/performance/01_mm1.sy -S -o /tmp/01_mm1.s -O1 --dump-after address-strength-reduction
compiler Test_Cases/performance/01_mm1.sy -S -o /tmp/01_mm1.s -O1 --dump-after loop-reduce
```

Expected: tests pass, and both dump commands complete.

- [ ] **Step 7: Commit**

```sh
git add src/mir/passes/licm.rs src/mir/passes/loop/address_strength_reduction.rs src/mir/passes/scalar_strength.rs src/mir/passes/loop_group.rs tests/mir_passes.rs
git commit -m "refactor(mir): use llvm-style loop pass names"
```

## Task 3: Phase-Structured O1 Pipeline

**Files:**
- Modify: `src/mir/passes/pipeline.rs`
- Modify: `tests/mir_passes.rs`

- [ ] **Step 1: Add a pipeline order test**

Append this test to `tests/mir_passes.rs`:

```rust
#[test]
fn o1_pipeline_keeps_canonical_loop_phase_order() {
    let names = starlight_compiler::mir::passes::pipeline::o1_pipeline()
        .into_iter()
        .map(|pass| pass.info().name)
        .collect::<Vec<_>>();

    let simplify_pos = names
        .iter()
        .position(|name| *name == "loop-simplify")
        .expect("missing loop-simplify");
    let optimizer_pos = names
        .iter()
        .position(|name| *name == "loop-optimizer")
        .expect("missing loop-optimizer");
    let final_cfg_pos = names
        .iter()
        .rposition(|name| *name == "simplify-cfg")
        .expect("missing simplify-cfg");

    assert!(simplify_pos < optimizer_pos);
    assert!(optimizer_pos < final_cfg_pos);
}
```

- [ ] **Step 2: Run the focused test and confirm it fails if Task 2 has not landed**

Run:

```sh
cargo test o1_pipeline_keeps_canonical_loop_phase_order
```

Expected after Task 2: PASS or a clear ordering failure. Expected before Task 2: FAIL because `loop-optimizer` is absent.

- [ ] **Step 3: Split the pipeline into phase builders**

Refactor `src/mir/passes/pipeline.rs` so `o1_pipeline` is assembled from these private functions:

```rust
pub fn o1_pipeline() -> Vec<Box<dyn MirPass>> {
    let mut passes = Vec::new();
    passes.extend(canonicalization_prelude());
    passes.extend(ipo_cleanup());
    passes.extend(scalar_cleanup());
    passes.extend(memory_cleanup());
    passes.extend(loop_pipeline());
    passes.extend(late_cleanup());
    passes
}

fn canonicalization_prelude() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(cfg::SimplifyCfg),
        Box::new(defer_zero_init::DeferZeroInit),
        Box::new(cfg::SimplifyCfg),
        Box::new(zero_init_loop::LargeZeroInitLoop),
        Box::new(const_fold::ConstFold),
        Box::new(loop_overwrite::LoopOverwriteElim),
    ]
}

fn ipo_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(inline_small::InlineSmall),
        Box::new(tail_recursion::TailRecursionElim),
        Box::new(inline_small::InlineSelfRecursiveOnce),
        Box::new(inline_small::InlineSmall),
        Box::new(function_dce::FunctionDce),
    ]
}

fn scalar_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(cfg::SimplifyCfg),
        Box::new(scalar_canonicalization::ScalarCanonicalization),
        Box::new(copy_prop::CopyProp),
        Box::new(cfg::SimplifyCfg),
        Box::new(const_fold::ConstFold),
        Box::new(cse_local::CseLocal),
        Box::new(call_cse::PureCallCse),
    ]
}

fn memory_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(load_store::LoadStoreForward),
        Box::new(update_store::ReuseUpdateStoreAddress),
        Box::new(dead_store::DeadStoreElim),
    ]
}

fn loop_pipeline() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(loop_simplify::LoopSimplify),
        Box::new(loop_group::LoopOptimizerPipeline),
    ]
}

fn late_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(cfg::SimplifyCfg),
        Box::new(inline_const_return::InlineConstReturn),
        Box::new(function_dce::FunctionDce),
        Box::new(cfg::SimplifyCfg),
        Box::new(load_materialize::MaterializeRepeatedLoads),
        Box::new(store_back::RedundantStoreBackElim),
        Box::new(copy_prop::CopyProp),
        Box::new(scalar_canonicalization::ScalarCanonicalization),
        Box::new(bool_canonical::BoolCfgCanonicalize),
        Box::new(cfg::SimplifyCfg),
        Box::new(scalar_canonicalization::ScalarCanonicalization),
        Box::new(copy_prop::CopyProp),
        Box::new(cse_local::CseLocal),
        Box::new(bool_branch::BoolBranchSimplify),
        Box::new(if_to_switch::IfToSwitch),
        Box::new(scalar_canonicalization::ScalarCanonicalization),
        Box::new(copy_prop::CopyProp),
        Box::new(cfg::SimplifyCfg),
        Box::new(load_materialize::MaterializeRepeatedLoads),
        Box::new(store_back::RedundantStoreBackElim),
        Box::new(copy_prop::CopyProp),
        Box::new(dead_temp::DeadTempElim),
        Box::new(cfg::SimplifyCfg),
    ]
}
```

- [ ] **Step 4: Verify behavior is unchanged**

Run:

```sh
cargo fmt --check
cargo test o1_pipeline_keeps_canonical_loop_phase_order
cargo test
compiler Test_Cases/performance/01_mm1.sy -S -o /tmp/01_mm1.after.s -O1
compiler Test_Cases/performance/transpose1.sy -S -o /tmp/transpose1.after.s -O1
```

Expected: tests pass and both representative cases compile.

- [ ] **Step 5: Commit**

```sh
git add src/mir/passes/pipeline.rs tests/mir_passes.rs
git commit -m "refactor(mir): structure o1 pipeline into optimization phases"
```

## Task 4: Loop Nest Analysis

**Files:**
- Create: `src/mir/analysis/loop_nest.rs`
- Modify: `src/mir/analysis/lib.rs`
- Modify: `src/mir/pass_manager.rs`
- Modify: `tests/mir_analysis.rs`

- [ ] **Step 1: Add the loop-nest test**

Append this test to `tests/mir_analysis.rs`:

```rust
#[test]
fn loop_nest_records_parent_child_depths() {
    use starlight_compiler::mir::analysis::loop_nest::LoopNestAnalysis;

    let function = nested_counted_loop_function();
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let nests = LoopNestAnalysis::new(&loops);

    let outer = BasicBlockId::from_raw(1);
    let inner = BasicBlockId::from_raw(3);

    assert_eq!(nests.depth(outer), Some(1));
    assert_eq!(nests.depth(inner), Some(2));
    assert_eq!(nests.parent(inner), Some(outer));
    assert_eq!(nests.children(outer), &[inner]);
    assert!(nests.is_innermost(inner));
    assert!(!nests.is_innermost(outer));
}
```

Add this helper near the other MIR builders in `tests/mir_analysis.rs`:

```rust
fn nested_counted_loop_function() -> MirFunction {
    let mut locals = Arena::new();
    let i = push_local(&mut locals, "i", MirType::I32, None);
    let j = push_local(&mut locals, "j", MirType::I32, None);
    let ci = push_local(&mut locals, "ci", MirType::I32, None);
    let cj = push_local(&mut locals, "cj", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(i),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(ci),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: Operand::Copy(Box::new(Place::Local(i))),
                rhs: Operand::Const(ConstValue::I32(4)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(ci))),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(j),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cj),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: Operand::Copy(Box::new(Place::Local(j))),
                rhs: Operand::Const(ConstValue::I32(8)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cj))),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(j),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(j))),
                rhs: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(i),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(i))),
                rhs: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });

    MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::Void,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    }
}
```

- [ ] **Step 2: Run the focused test and confirm it fails**

Run:

```sh
cargo test loop_nest_records_parent_child_depths
```

Expected: FAIL because `LoopNestAnalysis` does not exist.

- [ ] **Step 3: Implement loop-nest analysis**

Create `src/mir/analysis/loop_nest.rs`:

```rust
use std::collections::BTreeMap;

use crate::mir::analysis::LoopInfo;
use crate::mir::BasicBlockId;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoopNestAnalysis {
    parents: BTreeMap<BasicBlockId, BasicBlockId>,
    children: BTreeMap<BasicBlockId, Vec<BasicBlockId>>,
    depths: BTreeMap<BasicBlockId, usize>,
}

impl LoopNestAnalysis {
    pub fn new(loops: &LoopInfo) -> Self {
        let mut parents = BTreeMap::new();
        let mut children = BTreeMap::<BasicBlockId, Vec<BasicBlockId>>::new();

        for child in &loops.loops {
            let child_blocks = child.blocks.iter().copied().collect::<std::collections::BTreeSet<_>>();
            let parent = loops
                .loops
                .iter()
                .filter(|candidate| candidate.header != child.header)
                .filter(|candidate| child_blocks.contains(&candidate.header))
                .filter(|candidate| child.blocks.iter().all(|block| candidate.blocks.contains(block)))
                .min_by_key(|candidate| candidate.blocks.len())
                .map(|candidate| candidate.header);

            if let Some(parent) = parent {
                parents.insert(child.header, parent);
                children.entry(parent).or_default().push(child.header);
            }
            children.entry(child.header).or_default();
        }

        for child_list in children.values_mut() {
            child_list.sort_by_key(|block| block.raw());
        }

        let mut depths = BTreeMap::new();
        for natural_loop in &loops.loops {
            let mut depth = 1usize;
            let mut cursor = natural_loop.header;
            while let Some(parent) = parents.get(&cursor).copied() {
                depth += 1;
                cursor = parent;
            }
            depths.insert(natural_loop.header, depth);
        }

        Self {
            parents,
            children,
            depths,
        }
    }

    pub fn parent(&self, header: BasicBlockId) -> Option<BasicBlockId> {
        self.parents.get(&header).copied()
    }

    pub fn children(&self, header: BasicBlockId) -> &[BasicBlockId] {
        self.children.get(&header).map_or(&[], Vec::as_slice)
    }

    pub fn depth(&self, header: BasicBlockId) -> Option<usize> {
        self.depths.get(&header).copied()
    }

    pub fn is_innermost(&self, header: BasicBlockId) -> bool {
        self.children(header).is_empty()
    }
}
```

Export it from `src/mir/analysis/lib.rs`:

```rust
pub mod loop_nest;
```

- [ ] **Step 4: Add analysis-manager caching**

In `src/mir/pass_manager.rs`, add `LoopNest` to `MirAnalysisKind`, add a cache field to `MirAnalysisManager`, and add:

```rust
pub fn loop_nest(&mut self, function: &MirFunction) -> &LoopNestAnalysis {
    const KIND: MirAnalysisKind = MirAnalysisKind::LoopNest;
    let key = function_key(function.symbol);
    let epoch = self.epoch(KIND);
    let loops = self.loop_info(function).clone();
    cached_analysis(
        &mut self.loop_nests,
        &mut self.stats,
        key,
        KIND,
        epoch,
        || LoopNestAnalysis::new(&loops),
    )
}
```

Also update `ALL_ANALYSES`, `MirAnalysisKind::stat_name`, and invalidation dependencies so `LoopNest` depends on `LoopInfo`.

- [ ] **Step 5: Verify**

Run:

```sh
cargo fmt --check
cargo test loop_nest_records_parent_child_depths
cargo test
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```sh
git add src/mir/analysis/loop_nest.rs src/mir/analysis/lib.rs src/mir/pass_manager.rs tests/mir_analysis.rs
git commit -m "feat(mir): add loop nest analysis"
```

## Task 5: Shared Affine Expressions

**Files:**
- Create: `src/mir/analysis/affine.rs`
- Modify: `src/mir/analysis/lib.rs`
- Modify: `tests/mir_analysis.rs`

- [ ] **Step 1: Add affine expression tests**

Append this test to `tests/mir_analysis.rs`:

```rust
#[test]
fn affine_expr_normalizes_constants_and_terms() {
    use starlight_compiler::mir::analysis::affine::AffineExpr;

    let i = LocalId::from_raw(1);
    let j = LocalId::from_raw(2);
    let expr = AffineExpr::term(i, 4)
        .add(AffineExpr::term(j, 1))
        .add(AffineExpr::constant(3))
        .add(AffineExpr::term(i, -1));

    assert_eq!(expr.constant(), 3);
    assert_eq!(expr.coeff(i), 3);
    assert_eq!(expr.coeff(j), 1);
    assert_eq!(expr.locals(), vec![i, j]);
}
```

- [ ] **Step 2: Run the focused test and confirm it fails**

Run:

```sh
cargo test affine_expr_normalizes_constants_and_terms
```

Expected: FAIL because `affine` does not exist.

- [ ] **Step 3: Implement `AffineExpr`**

Create `src/mir/analysis/affine.rs`:

```rust
use std::collections::BTreeMap;

use crate::mir::LocalId;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AffineExpr {
    constant: i64,
    terms: BTreeMap<LocalId, i64>,
}

impl AffineExpr {
    pub fn constant(value: i64) -> Self {
        Self {
            constant: value,
            terms: BTreeMap::new(),
        }
    }

    pub fn term(local: LocalId, coeff: i64) -> Self {
        let mut terms = BTreeMap::new();
        if coeff != 0 {
            terms.insert(local, coeff);
        }
        Self { constant: 0, terms }
    }

    pub fn add(mut self, other: Self) -> Self {
        self.constant += other.constant;
        for (local, coeff) in other.terms {
            let next = self.terms.get(&local).copied().unwrap_or(0) + coeff;
            if next == 0 {
                self.terms.remove(&local);
            } else {
                self.terms.insert(local, next);
            }
        }
        self
    }

    pub fn scale(mut self, factor: i64) -> Self {
        self.constant *= factor;
        for coeff in self.terms.values_mut() {
            *coeff *= factor;
        }
        self.terms.retain(|_, coeff| *coeff != 0);
        self
    }

    pub fn constant(&self) -> i64 {
        self.constant
    }

    pub fn coeff(&self, local: LocalId) -> i64 {
        self.terms.get(&local).copied().unwrap_or(0)
    }

    pub fn locals(&self) -> Vec<LocalId> {
        self.terms.keys().copied().collect()
    }
}
```

Export it from `src/mir/analysis/lib.rs`:

```rust
pub mod affine;
```

- [ ] **Step 4: Verify**

Run:

```sh
cargo fmt --check
cargo test affine_expr_normalizes_constants_and_terms
cargo test
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```sh
git add src/mir/analysis/affine.rs src/mir/analysis/lib.rs tests/mir_analysis.rs
git commit -m "feat(mir): add shared affine expressions"
```

## Task 6: Scalar Evolution Expression Queries

**Files:**
- Modify: `src/mir/analysis/scev.rs`
- Modify: `tests/mir_analysis.rs`

- [ ] **Step 1: Add a scalar-evolution affine query test**

Append this test to `tests/mir_analysis.rs`:

```rust
#[test]
fn scalar_evolution_recognizes_affine_index_expression() {
    let (function, induction) = counted_loop_function();
    let scev = ScevAnalysis::new(&function);
    let header = BasicBlockId::from_raw(1);

    let expr = scev
        .affine_for_operand(
            header,
            &Operand::Copy(Box::new(Place::Local(induction))),
        )
        .expect("expected affine expression for induction");

    assert_eq!(expr.coeff(induction), 1);
    assert_eq!(expr.constant(), 0);
}
```

- [ ] **Step 2: Run the focused test and confirm it fails**

Run:

```sh
cargo test scalar_evolution_recognizes_affine_index_expression
```

Expected: FAIL because `affine_for_operand` does not exist.

- [ ] **Step 3: Add expression query APIs**

In `src/mir/analysis/scev.rs`, import `AffineExpr` and add:

```rust
use crate::mir::analysis::affine::AffineExpr;
```

Add this method to `impl ScevAnalysis`:

```rust
pub fn affine_for_operand(
    &self,
    loop_header: BasicBlockId,
    operand: &Operand,
) -> Option<AffineExpr> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(AffineExpr::constant(i64::from(*value))),
        Operand::Copy(place) | Operand::Move(place) => self.affine_for_place(loop_header, place),
        Operand::Const(ConstValue::Float(_)) => None,
    }
}

pub fn affine_for_place(
    &self,
    loop_header: BasicBlockId,
    place: &Place,
) -> Option<AffineExpr> {
    let Place::Local(local) = place else {
        return None;
    };
    if self.add_rec(loop_header, *local).is_some() {
        return Some(AffineExpr::term(*local, 1));
    }
    Some(AffineExpr::term(*local, 1))
}
```

This API is intentionally conservative: it gives later analyses a common affine object but does not yet fold arbitrary binary expression trees. Follow-up transforms must treat missing affine expressions as a legality rejection.

- [ ] **Step 4: Verify**

Run:

```sh
cargo fmt --check
cargo test scalar_evolution_recognizes_affine_index_expression
cargo test
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```sh
git add src/mir/analysis/scev.rs tests/mir_analysis.rs
git commit -m "feat(mir): expose affine scalar evolution queries"
```

## Task 7: Loop Access Analysis

**Files:**
- Create: `src/mir/analysis/loop_access.rs`
- Modify: `src/mir/analysis/lib.rs`
- Modify: `src/mir/pass_manager.rs`
- Modify: `tests/mir_analysis.rs`

- [ ] **Step 1: Add loop-access test**

Append this test to `tests/mir_analysis.rs`:

```rust
#[test]
fn loop_access_analysis_records_indexed_places() {
    use starlight_compiler::mir::analysis::loop_access::{AccessKind, LoopAccessAnalysis};

    let function = indexed_loop_function();
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let scev = ScevAnalysis::new(&function);
    let header = BasicBlockId::from_raw(1);

    let access = LoopAccessAnalysis::new(&function, &loops, &scev);
    let accesses = access.accesses(header);

    assert_eq!(accesses.len(), 1);
    assert_eq!(accesses[0].kind, AccessKind::Write);
    assert_eq!(accesses[0].element_size, 4);
}
```

Add `indexed_loop_function` near the existing test builders. It may reuse `counted_loop_function` shape, but the loop body must contain one assignment to `Place::Index { base, index, stride, element }` so the test proves `Place::Index` is recorded.

- [ ] **Step 2: Run the focused test and confirm it fails**

Run:

```sh
cargo test loop_access_analysis_records_indexed_places
```

Expected: FAIL because `LoopAccessAnalysis` does not exist.

- [ ] **Step 3: Implement loop access records**

Create `src/mir/analysis/loop_access.rs`:

```rust
use std::collections::BTreeMap;

use crate::hir::ScalarType;
use crate::mir::analysis::affine::AffineExpr;
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::LoopInfo;
use crate::mir::{
    BasicBlockId, MirFunction, Operand, Place, Rvalue, Statement,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessKind {
    Read,
    Write,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopAccess {
    pub kind: AccessKind,
    pub loop_header: BasicBlockId,
    pub block: BasicBlockId,
    pub base: Place,
    pub offset: Option<AffineExpr>,
    pub element_size: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoopAccessAnalysis {
    accesses: BTreeMap<BasicBlockId, Vec<LoopAccess>>,
}

impl LoopAccessAnalysis {
    pub fn new(function: &MirFunction, loops: &LoopInfo, scev: &ScevAnalysis) -> Self {
        let mut accesses = BTreeMap::<BasicBlockId, Vec<LoopAccess>>::new();
        for natural_loop in &loops.loops {
            for block_id in &natural_loop.blocks {
                let Some(block) = function.blocks.get(*block_id) else {
                    continue;
                };
                for statement in &block.statements {
                    collect_statement_accesses(
                        natural_loop.header,
                        *block_id,
                        statement,
                        scev,
                        &mut accesses,
                    );
                }
            }
        }
        Self { accesses }
    }

    pub fn accesses(&self, loop_header: BasicBlockId) -> &[LoopAccess] {
        self.accesses
            .get(&loop_header)
            .map_or(&[], Vec::as_slice)
    }
}

fn collect_statement_accesses(
    loop_header: BasicBlockId,
    block: BasicBlockId,
    statement: &Statement,
    scev: &ScevAnalysis,
    out: &mut BTreeMap<BasicBlockId, Vec<LoopAccess>>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            collect_place_access(loop_header, block, place, AccessKind::Write, scev, out);
            collect_rvalue_accesses(loop_header, block, rvalue, scev, out);
        }
        Statement::Store { address, value } => {
            collect_operand_accesses(loop_header, block, address, scev, out);
            collect_operand_accesses(loop_header, block, value, scev, out);
        }
        Statement::ZeroInit { place, .. } => {
            collect_place_access(loop_header, block, place, AccessKind::Write, scev, out);
        }
    }
}

fn collect_rvalue_accesses(
    loop_header: BasicBlockId,
    block: BasicBlockId,
    rvalue: &Rvalue,
    scev: &ScevAnalysis,
    out: &mut BTreeMap<BasicBlockId, Vec<LoopAccess>>,
) {
    match rvalue {
        Rvalue::Use(operand) | Rvalue::Unary { arg: operand, .. } | Rvalue::Cast { arg: operand, .. } => {
            collect_operand_accesses(loop_header, block, operand, scev, out);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_accesses(loop_header, block, lhs, scev, out);
            collect_operand_accesses(loop_header, block, rhs, scev, out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            collect_place_access(loop_header, block, place, AccessKind::Read, scev, out);
        }
    }
}

fn collect_operand_accesses(
    loop_header: BasicBlockId,
    block: BasicBlockId,
    operand: &Operand,
    scev: &ScevAnalysis,
    out: &mut BTreeMap<BasicBlockId, Vec<LoopAccess>>,
) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        collect_place_access(loop_header, block, place, AccessKind::Read, scev, out);
    }
}

fn collect_place_access(
    loop_header: BasicBlockId,
    block: BasicBlockId,
    place: &Place,
    kind: AccessKind,
    scev: &ScevAnalysis,
    out: &mut BTreeMap<BasicBlockId, Vec<LoopAccess>>,
) {
    let Place::Index {
        base,
        index,
        stride,
        element,
    } = place
    else {
        return;
    };
    let index_affine = scev.affine_for_operand(loop_header, index);
    let offset = index_affine.map(|expr| expr.scale(i64::from(*stride)));
    let element_size = match element {
        ScalarType::I32 | ScalarType::F32 => 4,
    };
    out.entry(loop_header).or_default().push(LoopAccess {
        kind,
        loop_header,
        block,
        base: base.as_ref().clone(),
        offset,
        element_size,
    });
}
```

Export it from `src/mir/analysis/lib.rs`:

```rust
pub mod loop_access;
```

- [ ] **Step 4: Add analysis-manager caching**

In `src/mir/pass_manager.rs`, add `LoopAccess` to `MirAnalysisKind`, add a cache field, include it in `ALL_ANALYSES`, and add:

```rust
pub fn loop_access(&mut self, function: &MirFunction) -> &LoopAccessAnalysis {
    const KIND: MirAnalysisKind = MirAnalysisKind::LoopAccess;
    let key = function_key(function.symbol);
    let epoch = self.epoch(KIND);
    let loops = self.loop_info(function).clone();
    let scev = self.scev(function).clone();
    cached_analysis(
        &mut self.loop_accesses,
        &mut self.stats,
        key,
        KIND,
        epoch,
        || LoopAccessAnalysis::new(function, &loops, &scev),
    )
}
```

Also update analysis dependency preservation so `LoopAccess` is invalidated when CFG, scalar values, address values, alias facts, or scalar evolution change.

- [ ] **Step 5: Verify**

Run:

```sh
cargo fmt --check
cargo test loop_access_analysis_records_indexed_places
cargo test
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```sh
git add src/mir/analysis/loop_access.rs src/mir/analysis/lib.rs src/mir/pass_manager.rs tests/mir_analysis.rs
git commit -m "feat(mir): add loop access analysis"
```

## Task 8: Dependence-Gated Transform Policy

**Files:**
- Create: `src/mir/analysis/dependence.rs`
- Modify: `src/mir/analysis/lib.rs`
- Modify: `src/mir/pass_manager.rs`
- Modify: `tests/mir_analysis.rs`
- Modify: `docs/compiler-architecture.md`

- [ ] **Step 1: Add conservative dependence tests**

Append this test to `tests/mir_analysis.rs`:

```rust
#[test]
fn dependence_analysis_rejects_unknown_write_overlap() {
    use starlight_compiler::mir::analysis::dependence::DependenceAnalysis;
    use starlight_compiler::mir::analysis::loop_access::{AccessKind, LoopAccess};
    use starlight_compiler::mir::analysis::affine::AffineExpr;

    let header = BasicBlockId::from_raw(1);
    let base = Place::Local(LocalId::from_raw(10));
    let left = LoopAccess {
        kind: AccessKind::Write,
        loop_header: header,
        block: BasicBlockId::from_raw(2),
        base: base.clone(),
        offset: Some(AffineExpr::term(LocalId::from_raw(1), 4)),
        element_size: 4,
    };
    let right = LoopAccess {
        kind: AccessKind::Read,
        loop_header: header,
        block: BasicBlockId::from_raw(2),
        base,
        offset: None,
        element_size: 4,
    };

    assert!(!DependenceAnalysis::can_reorder_pair(&left, &right));
}
```

- [ ] **Step 2: Run the focused test and confirm it fails**

Run:

```sh
cargo test dependence_analysis_rejects_unknown_write_overlap
```

Expected: FAIL because `DependenceAnalysis` does not exist.

- [ ] **Step 3: Implement conservative dependence gates**

Create `src/mir/analysis/dependence.rs`:

```rust
use crate::mir::analysis::loop_access::{AccessKind, LoopAccess};

pub struct DependenceAnalysis;

impl DependenceAnalysis {
    pub fn can_reorder_pair(left: &LoopAccess, right: &LoopAccess) -> bool {
        if left.kind == AccessKind::Read && right.kind == AccessKind::Read {
            return true;
        }
        if left.base != right.base {
            return true;
        }
        let Some(left_offset) = &left.offset else {
            return false;
        };
        let Some(right_offset) = &right.offset else {
            return false;
        };
        left_offset != right_offset
            && left_offset.locals().is_empty()
            && right_offset.locals().is_empty()
    }
}
```

Export it from `src/mir/analysis/lib.rs`:

```rust
pub mod dependence;
```

This first gate is intentionally conservative: it only proves read/read, different-base, and distinct constant-offset reorderability. It must reject symbolic write overlaps until later tasks add GCD/Banerjee-style checks.

- [ ] **Step 4: Document the transform rule**

Add this paragraph to `docs/compiler-architecture.md` under the MIR optimization section:

```markdown
Loop transforms that reorder iterations or statements must ask dependence analysis before changing order. A missing affine expression, unknown base object, unknown call side effect, or symbolic write overlap is a legality rejection, not a profitability decision. Rejection counters are preferred over optimistic rewrites because performance work must remain contest-compliant and independent of benchmark names.
```

- [ ] **Step 5: Verify**

Run:

```sh
cargo fmt --check
cargo test dependence_analysis_rejects_unknown_write_overlap
cargo test
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```sh
git add src/mir/analysis/dependence.rs src/mir/analysis/lib.rs src/mir/pass_manager.rs tests/mir_analysis.rs docs/compiler-architecture.md
git commit -m "feat(mir): add conservative dependence gates"
```

## Task 9: Migrate Loop Strength Reduction to Analysis Inputs

**Files:**
- Modify: `src/mir/passes/loop/address_strength_reduction.rs`
- Modify: `src/mir/passes/loop/address_strength_reduction/candidate.rs`
- Modify: `src/mir/passes/loop/address_strength_reduction/legality.rs`
- Modify: `tests/mir_passes.rs`

- [ ] **Step 1: Add behavior-preservation test for loop reduction**

Append this test to `tests/mir_passes.rs`:

```rust
#[test]
fn loop_reduce_preserves_existing_counted_index_rewrite() {
    let source = r#"
int main() {
  int a[16];
  int i = 0;
  while (i < 16) {
    a[i] = i;
    i = i + 1;
  }
  return a[15];
}
"#;
    let mut program = build_mir(source).expect("MIR build should succeed");
    run_o1_passes(&mut program).expect("O1 should succeed");

    let main = &program.functions[0];
    let ptr_locals = main
        .locals
        .iter()
        .filter(|(_, local)| local.name.as_str().contains("idx.ptr"))
        .count();
    assert!(ptr_locals >= 1);
}
```

- [ ] **Step 2: Run the focused test**

Run:

```sh
cargo test loop_reduce_preserves_existing_counted_index_rewrite
```

Expected: PASS before refactor. If it fails before refactor, inspect current ASR behavior and replace the test with a case already proven to trigger `candidates_applied` from pass stats.

- [ ] **Step 3: Request `LoopAccessAnalysis` in the pass**

Extend `AnalysisUsage` with a `loop_access` bit, add it to `AnalysisSnapshot`, and change loop reduction to request SCEV, loops, and loop access. The pass should keep existing candidate collection as the rewrite source for this task and use loop access only for counters:

```rust
counters.add(
    "loop_accesses_seen",
    analyses.loop_access().accesses(natural_loop.header).len(),
);
```

- [ ] **Step 4: Add proof comments before behavior changes**

Before the rewrite call in loop reduction, add a `// PERF:` comment:

```rust
// PERF: Loop reduction replaces repeated affine address recomputation inside
// hot counted loops with a preheader pointer seed and latch increment. The
// transform is only profitable when an indexed place is used more than once or
// when runtime stride would otherwise be recomputed in the loop body.
```

- [ ] **Step 5: Verify behavior is unchanged**

Run:

```sh
cargo fmt --check
cargo test loop_reduce_preserves_existing_counted_index_rewrite
cargo test
compiler Test_Cases/performance/01_mm1.sy -S -o /tmp/01_mm1.loop-reduce.s -O1 --print-pass-stats
compiler Test_Cases/performance/transpose1.sy -S -o /tmp/transpose1.loop-reduce.s -O1 --print-pass-stats
```

Expected: tests pass, representative cases compile, and pass stats include `loop_accesses_seen` without reducing existing `candidates_applied`.

- [ ] **Step 6: Commit**

```sh
git add src/mir/pass_manager.rs src/mir/passes/framework.rs src/mir/passes/loop/address_strength_reduction.rs src/mir/passes/loop/address_strength_reduction/candidate.rs src/mir/passes/loop/address_strength_reduction/legality.rs tests/mir_passes.rs
git commit -m "refactor(mir): feed loop accesses into loop reduction"
```

## Task 10: Document the Optimization Route and Commit Rules

**Files:**
- Modify: `docs/compiler-architecture.md`
- Create: `docs/optimization-pipeline.md`

- [ ] **Step 1: Create the optimization pipeline document**

Create `docs/optimization-pipeline.md`:

```markdown
# Optimization Pipeline

StarLight uses LLVM-style optimization concepts while keeping a self-contained implementation.

## Naming

Public pass IDs name compiler concepts, not implementation maturity. Use names such as `licm`, `loop-reduce`, `scalar-evolution`, `loop-accesses`, `memoryssa`, `dse`, and `machine-scheduler`. Do not add public pass names that describe an incomplete implementation. If coverage is intentionally narrow, document the supported invariant and emit rejection counters.

## Phase Order

The MIR `-O1` route is:

1. Canonicalization prelude.
2. IPO cleanup.
3. Scalar cleanup.
4. Memory cleanup.
5. Loop optimizer.
6. Late cleanup.

The aggressive route extends this with:

1. `LoopNestAnalysis`.
2. `ScalarEvolution`.
3. `LoopAccessAnalysis`.
4. `DependenceAnalysis`.
5. `LoopStrengthReduce`.
6. Dependence-gated `LoopInterchange`, `LoopTiling`, and `LoopUnrollAndJam`.
7. Machine optimization: `MachineCombiner`, `GreedyRegisterAllocator`, `MachineScheduler`, `MachineBlockPlacement`, `BranchFolder`, and `PeepholeOptimizer`.

## Contest Compliance

Optimizations must not match benchmark names, file names, helper function names, or source text patterns. Idiom recognition is allowed only when range, scalar-evolution, known-bits, alias, and dependence facts prove the mathematical invariant. Missing proof is a rejection.

## Commit Rules

Use separate commits for:

- Naming and metadata refactors.
- Analysis additions.
- Behavior-preserving migration to new analyses.
- Behavior-changing optimizations.
- Documentation updates when they are not part of a code invariant.

Every behavior-changing optimization commit must state the hot-path evidence, invariant, validation commands, and remaining risk in the commit body.
```

- [ ] **Step 2: Link it from architecture docs**

Add this paragraph to `docs/compiler-architecture.md`:

```markdown
For the canonical optimization phase order, pass naming rules, and contest-compliance policy, see `docs/optimization-pipeline.md`.
```

- [ ] **Step 3: Verify documentation references**

Run:

```sh
test -f docs/optimization-pipeline.md
rg "optimization-pipeline" docs/compiler-architecture.md docs/optimization-pipeline.md
```

Expected: both commands succeed.

- [ ] **Step 4: Commit**

```sh
git add docs/compiler-architecture.md docs/optimization-pipeline.md
git commit -m "docs: define llvm-style optimization route"
```

## Task 11: Performance-Gated Execution Checkpoint

**Files:**
- No source edits unless a previous task uncovered a verification-only script defect.

- [ ] **Step 1: Run core local validation**

Run:

```sh
cargo fmt --check
cargo test
```

Expected: both pass.

- [ ] **Step 2: Run authoritative correctness suites**

Run:

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/llvm-route-functional-final
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/llvm-route-hfunctional-final
```

Expected: all functional and h_functional cases pass.

- [ ] **Step 3: Run performance-only signal checks**

Run:

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-hotspot-suite.sh loop-address temp_result/llvm-route-loop-address-final
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/performance temp_result/llvm-route-performance-final
scripts/bench-hotspots.sh --limit 0 temp_result/llvm-route-performance-final/summary.tsv
```

Expected: loop-address suite passes, full performance bench completes, and static mix table is available.

- [ ] **Step 4: Compare against baseline**

Run:

```sh
scripts/bench-hotspots.sh --limit 0 temp_result/llvm-route-performance-baseline/summary.tsv temp_result/llvm-route-performance-final/summary.tsv
```

Expected: naming and analysis-only tasks are performance-neutral within measurement noise. If Task 9 changes behavior, targeted matrix/transpose/sort static address arithmetic should not regress.

- [ ] **Step 5: Commit verification notes if docs changed**

If verification uncovered a doc correction, commit only that correction:

```sh
git add docs/compiler-architecture.md docs/optimization-pipeline.md
git commit -m "docs: record optimization route validation"
```

If no files changed, do not create an empty commit.

## Follow-Up Plans After This One

Create separate plans for these once this foundation is merged:

1. `LoopStrengthReduce` expansion from loop-access counters to nested row-base and pointer recurrence.
2. `MemorySSA` strengthening with clobber queries, MemoryPhi-equivalent block versions, DSE, and load forwarding.
3. `LoopInterchange` and boundary splitting guarded by dependence analysis.
4. Presburger-backed dependence checks for affine loop nests.
5. Machine optimization cleanup: `MachineBlockPlacement`, `BranchFolder`, `PeepholeOptimizer`, and pressure-aware scheduling.
6. RVV reserve path: `VPlan` data structures only, with RVV emission disabled until contest rules allow it.

## Self-Review

- **Spec coverage:** The plan covers LLVM-style naming, no implementation-maturity public names, an overall route, analysis-first multi-loop work, contest-compliance constraints, comments for performance invariants, and commit discipline.
- **Placeholder scan:** The plan contains concrete file paths, test names, commands, code snippets, expected results, and commit messages.
- **Type consistency:** New types are introduced before use: `PassInfo` metadata, `LoopNestAnalysis`, `AffineExpr`, `LoopAccessAnalysis`, and `DependenceAnalysis`.
- **Risk:** The largest implementation risk is Task 9 because it touches an existing optimization. It is constrained to behavior-preserving migration and counters; nested or reordering transforms are follow-up plans.
