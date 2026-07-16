use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::mir::analysis::polyhedral::scop::{
    ScopAccessKind, ScopAccessObject, ScopAnalysis, ScopLoop, ScopRegion, ScopReject,
};
use crate::mir::analysis::polyhedral::{
    FusionVersioningProof, FusionVersioningReject, RegionProofReject, RegionProofSummary,
    prove_fusion_regions, prove_row_major_fusion_guard,
};
use crate::mir::core::cfg::replace_all_targets;
use crate::mir::core::expr::{binary_i32, const_i32, copy_local};
use crate::mir::core::remap::{BlockMap, LocalMap, remap_statement, remap_terminator};
use crate::mir::core::visit::{statement_def_place, visit_statement_use_locals};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Place, Statement, Terminator,
};

/// Fuses adjacent, equal-domain producer/consumer SCoPs.
///
/// This first code generator deliberately handles only one straight-line body
/// in each two-dimensional perfect nest. Cross-region RAW/WAR/WAW legality is
/// either proved by the exact polyhedral substrate or by a fail-closed
/// row-major injectivity guard with an unchanged slow path.
pub struct PolyhedralFusion;

impl MirPass for PolyhedralFusion {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("polyhedral-fusion", "STARLIGHT_DISABLE_POLYHEDRAL_FUSION")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut counters = PassCounters::default();
        let mut changed = false;
        let mut added_locals = false;

        for function in &mut program.functions {
            counters.inc("functions_seen");
            if let Err(reason) = ScopAnalysis::preflight(function) {
                counters.inc("regions_considered");
                record_scop_rejection(&mut counters, reason, 1);
                continue;
            }

            // PERF: LoopNest parent discovery is quadratic in the number of
            // natural loops. Apply the cheap LoopInfo cap before building the
            // full SCoP analysis snapshot.
            let loop_gate = {
                let loop_info = ctx.analyses.loop_info(function);
                ScopAnalysis::preflight_loop_info(loop_info)
            };
            if let Err(reason) = loop_gate {
                counters.inc("regions_considered");
                record_scop_rejection(&mut counters, reason, 1);
                continue;
            }

            let analyses = ctx.snapshot_function(function, POLYHEDRAL_ANALYSES);
            let candidates = plan_function(function, &analyses, &mut counters)?;
            if candidates.is_empty() {
                continue;
            }

            // All plans borrow one immutable analysis epoch. Validate every
            // recorded slot before mutating, then apply only disjoint plans.
            for candidate in &candidates {
                candidate.rewrite.validate(function)?;
            }
            for candidate in candidates {
                let PlannedFusion {
                    rewrite,
                    proof,
                    forwardable_raw_pairs,
                } = candidate;
                let versioned = rewrite.is_versioned();
                let guarded_pairs = rewrite.guarded_conflicting_pairs();
                rewrite.apply(function)?;
                counters.inc("rewrites");
                counters.add("forwardable_raw_pairs", forwardable_raw_pairs);
                if versioned {
                    counters.inc("versioned_rewrites");
                    counters.add("guarded_conflicting_pairs", guarded_pairs);
                    added_locals = true;
                }
                if let Some(proof) = proof {
                    counters.add("dependence_pairs_analyzed", proof.access_pairs());
                    counters.add(
                        "dependence_relations_proven_nonempty",
                        proof.dependence_relations(),
                    );
                    counters.add("schedule_work_units", proof.schedule_work());
                }
                changed = true;
            }
        }

        counters.record(self.info().name, ctx);
        let mut change = ChangeSet::cfg();
        if added_locals {
            change = change.union(ChangeSet::locals());
        }
        Ok(change.preserved_if(changed))
    }
}

const POLYHEDRAL_ANALYSES: AnalysisUsage = AnalysisUsage {
    cfg: true,
    dom: true,
    loops: true,
    loop_nest: true,
    alias: true,
    range: true,
    scev: true,
    ..AnalysisUsage::none()
};

struct PlannedFusion {
    rewrite: FusionRewrite,
    proof: Option<RegionProofSummary>,
    forwardable_raw_pairs: usize,
}

fn plan_function(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<Vec<PlannedFusion>, CompileError> {
    let Some(cfg) = analyses.cfg.as_ref() else {
        return Err(missing_analysis("cfg"));
    };
    let Some(dominators) = analyses.dom.as_ref() else {
        return Err(missing_analysis("dominator tree"));
    };
    let Some(loop_info) = analyses.loops.as_ref() else {
        return Err(missing_analysis("loop info"));
    };
    let Some(loop_nest) = analyses.loop_nest.as_ref() else {
        return Err(missing_analysis("loop nest"));
    };
    let Some(scev) = analyses.scev.as_ref() else {
        return Err(missing_analysis("SCEV"));
    };
    let Some(alias) = analyses.alias.as_ref() else {
        return Err(missing_analysis("alias facts"));
    };
    let Some(ranges) = analyses.range.as_ref() else {
        return Err(missing_analysis("range facts"));
    };

    let analysis = ScopAnalysis::from_analyses(
        function, cfg, dominators, loop_info, loop_nest, scev, alias, ranges,
    );
    let statistics = analysis.statistics();
    counters.add("regions_considered", statistics.considered());
    counters.add("regions_accepted", statistics.accepted());
    for (&reason, &count) in statistics.rejection_counts() {
        record_scop_rejection(counters, reason, count);
    }

    // PERF: accepted regions are bounded, but indexing by preheader keeps
    // sibling lookup O(R log R) instead of testing every region pair.
    let mut by_preheader = BTreeMap::new();
    for (index, region) in analysis.regions().iter().enumerate() {
        let Some(root) = region.whole_perfect_band().and_then(|loops| loops.first()) else {
            continue;
        };
        if by_preheader.insert(root.preheader(), index).is_some() {
            counters.reject(Reject::AmbiguousSuccessor);
        }
    }

    let mut candidates = Vec::new();
    let mut claimed_blocks = BTreeSet::new();
    for left in analysis.regions() {
        let Some(left_root) = left.whole_perfect_band().and_then(|loops| loops.first()) else {
            continue;
        };
        let Some(&right_index) = by_preheader.get(&left_root.exit()) else {
            continue;
        };
        let Some(right) = analysis.regions().get(right_index) else {
            continue;
        };
        counters.inc("candidates_considered");
        match plan_pair(function, cfg, left, right) {
            Ok(candidate) => {
                if candidate
                    .rewrite
                    .touched_blocks()
                    .any(|block| claimed_blocks.contains(&block))
                {
                    counters.reject(Reject::OverlappingRewrite);
                    continue;
                }
                claimed_blocks.extend(candidate.rewrite.touched_blocks());
                candidates.push(candidate);
            }
            Err(reason) => counters.reject(reason),
        }
    }
    Ok(candidates)
}

fn plan_pair(
    function: &MirFunction,
    cfg: &crate::mir::analysis::Cfg,
    left: &ScopRegion,
    right: &ScopRegion,
) -> Result<PlannedFusion, Reject> {
    let Some(left_loops) = left.whole_perfect_band() else {
        return Err(Reject::NotTwoDimensional);
    };
    let Some(right_loops) = right.whole_perfect_band() else {
        return Err(Reject::NotTwoDimensional);
    };
    let [left_outer, left_inner] = left_loops else {
        return Err(Reject::NotTwoDimensional);
    };
    let [right_outer, right_inner] = right_loops else {
        return Err(Reject::NotTwoDimensional);
    };
    if !same_symbol_schema(left, right)
        || !left_outer.has_same_control_as(right_outer)
        || !left_inner.has_same_control_as(right_inner)
    {
        return Err(Reject::DomainMismatch);
    }
    if left_inner.control_depends_on(left_outer) != right_inner.control_depends_on(right_outer) {
        return Err(Reject::DomainMismatch);
    }
    if cfg.predecessors(right_outer.preheader()) != [left_outer.header()] {
        return Err(Reject::NotAdjacent);
    }

    // Eliminating the right control bundle is valid only when a distinct IV
    // is not observed after the right SCoP. Equal IVs already receive the same
    // terminal value from the retained left control bundle.
    for (left_loop, right_loop) in left_loops.iter().zip(right_loops) {
        if left_loop.iterator() != right_loop.iterator()
            && right.live_outs().contains(&right_loop.iterator())
        {
            return Err(Reject::IteratorLiveOut);
        }
    }
    if body_scalar_effects_conflict(function, left, right)? {
        return Err(Reject::ScalarConflict);
    }

    let forwardable_raw_pairs = count_forwardable_raw_pairs(left, right);
    if forwardable_raw_pairs == 0 {
        return Err(Reject::NoMemoryRoundTrip);
    }

    let rewrite = FusionRewrite::new(function, left, right)?;
    match prove_fusion_regions(left, right) {
        Ok(proof) => Ok(PlannedFusion {
            rewrite,
            proof: Some(proof),
            forwardable_raw_pairs,
        }),
        Err(RegionProofReject::DependenceUnknown | RegionProofReject::LegalityUnknown) => {
            // The general Presburger route could not decide this dynamic
            // domain. Enter an independent, complete row-major proof only for
            // an `Unknown` result; a proved-illegal schedule or malformed
            // analysis contract must remain a hard rejection.
            let guard = prove_row_major_fusion_guard(left, right).map_err(Reject::from_guard)?;
            // PERF: Cloning a two-level nest is not justified when the
            // injective fast domain contains fewer than four columns; even
            // perfect fusion would save at most three round trips per row.
            if guard.max_extent() < 4 {
                return Err(Reject::GuardNotProfitable);
            }
            let rewrite = rewrite.with_runtime_guard(function, left, guard)?;
            Ok(PlannedFusion {
                rewrite,
                proof: None,
                forwardable_raw_pairs,
            })
        }
        Err(reason) => Err(Reject::from_proof(reason)),
    }
}

fn same_symbol_schema(left: &ScopRegion, right: &ScopRegion) -> bool {
    left.symbols().len() == right.symbols().len()
        && left
            .symbols()
            .iter()
            .zip(right.symbols())
            .all(|(left, right)| left.local() == right.local())
}

fn count_forwardable_raw_pairs(left: &ScopRegion, right: &ScopRegion) -> usize {
    let mut pairs = 0_usize;
    for left_statement in left.statements() {
        for producer in left_statement.accesses() {
            if producer.kind() != ScopAccessKind::Write
                || matches!(producer.object(), ScopAccessObject::Scalar(_))
            {
                continue;
            }
            for right_statement in right.statements() {
                for consumer in right_statement.accesses() {
                    if consumer.kind() == ScopAccessKind::Read
                        && producer.has_same_address_as(consumer)
                    {
                        pairs = pairs.saturating_add(1);
                    }
                }
            }
        }
    }
    pairs
}

fn body_scalar_effects_conflict(
    function: &MirFunction,
    left: &ScopRegion,
    right: &ScopRegion,
) -> Result<bool, Reject> {
    let (left_defs, left_uses) = body_scalar_effects(function, left)?;
    let (right_defs, right_uses) = body_scalar_effects(function, right)?;
    Ok(left_defs
        .iter()
        .any(|local| right_defs.contains(local) || right_uses.contains(local))
        || right_defs
            .iter()
            .any(|local| left_defs.contains(local) || left_uses.contains(local)))
}

fn body_scalar_effects(
    function: &MirFunction,
    region: &ScopRegion,
) -> Result<(BTreeSet<LocalId>, BTreeSet<LocalId>), Reject> {
    let mut defs = BTreeSet::new();
    let mut uses = BTreeSet::new();
    for scop_statement in region.statements() {
        let statements = function
            .blocks
            .get(scop_statement.block())
            .and_then(|block| block.statements.get(scop_statement.statement_range()))
            .ok_or(Reject::BodyShape)?;
        for statement in statements {
            if let Some(Place::Local(local)) = statement_def_place(statement) {
                defs.insert(*local);
            }
            visit_statement_use_locals(statement, &mut |local| {
                uses.insert(local);
            });
        }
    }
    Ok((defs, uses))
}

#[derive(Clone)]
struct StatementSlice {
    block: BasicBlockId,
    range: std::ops::Range<usize>,
    original: Vec<Statement>,
}

struct FusionRewrite {
    left_header: BasicBlockId,
    connector: BasicBlockId,
    final_exit: BasicBlockId,
    original_header_terminator: Terminator,
    original_connector: BasicBlock,
    left_body: StatementSlice,
    right_body: StatementSlice,
    mapped_right_body: Vec<Statement>,
    touched_blocks: BTreeSet<BasicBlockId>,
    versioning: Option<VersionedFusionRewrite>,
}

struct VersionedFusionRewrite {
    guard: FusionVersioningProof,
    preheader: BasicBlockId,
    original_preheader: BasicBlock,
    cloned_blocks: Vec<(BasicBlockId, BasicBlock)>,
}

impl FusionRewrite {
    fn new(function: &MirFunction, left: &ScopRegion, right: &ScopRegion) -> Result<Self, Reject> {
        let Some(left_loops) = left.whole_perfect_band() else {
            return Err(Reject::NotTwoDimensional);
        };
        let Some(right_loops) = right.whole_perfect_band() else {
            return Err(Reject::NotTwoDimensional);
        };
        let [left_outer, left_inner] = left_loops else {
            return Err(Reject::NotTwoDimensional);
        };
        let [right_outer, right_inner] = right_loops else {
            return Err(Reject::NotTwoDimensional);
        };
        if left_outer.exit() != right_outer.preheader() {
            return Err(Reject::NotAdjacent);
        }
        if !is_discardable_outer_preheader(function, right_outer) {
            return Err(Reject::ConnectorEffects);
        }
        let original_connector = function
            .blocks
            .get(right_outer.preheader())
            .cloned()
            .ok_or(Reject::ConnectorEffects)?;
        let left_body = body_slice(function, left, left_inner)?;
        let right_body = body_slice(function, right, right_inner)?;

        let mut iterator_map = LocalMap::default();
        for (left_loop, right_loop) in left_loops.iter().zip(right_loops) {
            iterator_map.insert(right_loop.iterator(), left_loop.iterator());
        }
        let mapped_right_body = right_body
            .original
            .iter()
            .map(|statement| remap_statement(statement, &iterator_map))
            .collect();

        let original_header_terminator = function
            .blocks
            .get(left_outer.header())
            .map(|block| block.terminator.clone())
            .ok_or(Reject::ControlShape)?;
        let targets_connector = crate::mir::core::cfg::terminator_edges(
            left_outer.header(),
            &original_header_terminator,
        )
        .iter()
        .filter(|edge| edge.to == right_outer.preheader())
        .count();
        if targets_connector != 1 {
            return Err(Reject::ControlShape);
        }

        let mut touched_blocks = left.blocks().iter().copied().collect::<BTreeSet<_>>();
        touched_blocks.extend(right.blocks().iter().copied());
        touched_blocks.insert(right_outer.preheader());
        touched_blocks.insert(right_outer.exit());

        Ok(Self {
            left_header: left_outer.header(),
            connector: right_outer.preheader(),
            final_exit: right_outer.exit(),
            original_header_terminator,
            original_connector,
            left_body,
            right_body,
            mapped_right_body,
            touched_blocks,
            versioning: None,
        })
    }

    fn with_runtime_guard(
        mut self,
        function: &MirFunction,
        left: &ScopRegion,
        guard: FusionVersioningProof,
    ) -> Result<Self, Reject> {
        let [left_outer, _] = left.loops() else {
            return Err(Reject::NotTwoDimensional);
        };
        let preheader = left_outer.preheader();
        let original_preheader = function
            .blocks
            .get(preheader)
            .cloned()
            .ok_or(Reject::VersioningControlShape)?;
        if original_preheader.terminator != Terminator::Goto(self.left_header) {
            return Err(Reject::VersioningControlShape);
        }

        let mut seen = BTreeSet::new();
        let mut cloned_blocks = Vec::with_capacity(left.blocks().len());
        let mut cloned_statements = 0_usize;
        for block_id in left.blocks() {
            if !seen.insert(*block_id) {
                return Err(Reject::VersioningControlShape);
            }
            let block = function
                .blocks
                .get(*block_id)
                .cloned()
                .ok_or(Reject::VersioningControlShape)?;
            cloned_statements = cloned_statements
                .checked_add(block.statements.len())
                .ok_or(Reject::GuardGrowth)?;
            cloned_blocks.push((*block_id, block));
        }
        if !seen.contains(&self.left_header) || !seen.contains(&self.left_body.block) {
            return Err(Reject::VersioningControlShape);
        }
        cloned_statements = cloned_statements
            .checked_add(self.mapped_right_body.len())
            .ok_or(Reject::GuardGrowth)?;
        // PERF: Keep runtime versioning bounded. Beyond this point duplicating
        // the slow loop can pressure BOOM's instruction cache more than one
        // eliminated producer/consumer phase can repay.
        if cloned_blocks.len() > 8 || cloned_statements > 64 {
            return Err(Reject::GuardGrowth);
        }

        self.touched_blocks.insert(preheader);
        self.versioning = Some(VersionedFusionRewrite {
            guard,
            preheader,
            original_preheader,
            cloned_blocks,
        });
        Ok(self)
    }

    const fn is_versioned(&self) -> bool {
        self.versioning.is_some()
    }

    fn guarded_conflicting_pairs(&self) -> usize {
        self.versioning
            .as_ref()
            .map_or(0, |versioning| versioning.guard.conflicting_pairs())
    }

    fn touched_blocks(&self) -> impl Iterator<Item = BasicBlockId> + '_ {
        self.touched_blocks.iter().copied()
    }

    fn validate(&self, function: &MirFunction) -> Result<(), CompileError> {
        let header = function
            .blocks
            .get(self.left_header)
            .ok_or_else(|| invalidated_plan("left header disappeared"))?;
        if header.terminator != self.original_header_terminator {
            return Err(invalidated_plan("left exit edge changed"));
        }
        let connector = function
            .blocks
            .get(self.connector)
            .ok_or_else(|| invalidated_plan("connector disappeared"))?;
        if connector != &self.original_connector {
            return Err(invalidated_plan("connector changed"));
        }
        validate_slice(function, &self.left_body)?;
        validate_slice(function, &self.right_body)?;
        if let Some(versioning) = &self.versioning {
            let preheader = function
                .blocks
                .get(versioning.preheader)
                .ok_or_else(|| invalidated_plan("versioning preheader disappeared"))?;
            if preheader != &versioning.original_preheader {
                return Err(invalidated_plan("versioning preheader changed"));
            }
            for (block_id, original) in &versioning.cloned_blocks {
                let block = function
                    .blocks
                    .get(*block_id)
                    .ok_or_else(|| invalidated_plan("versioned loop block disappeared"))?;
                if block != original {
                    return Err(invalidated_plan("versioned loop block changed"));
                }
            }
        }
        Ok(())
    }

    fn apply(mut self, function: &mut MirFunction) -> Result<(), CompileError> {
        self.validate(function)?;

        if let Some(versioning) = self.versioning.take() {
            return self.apply_versioned(function, versioning);
        }

        // PERF: one body splice removes an entire hot sibling nest without
        // adding blocks or locals. The immediately following generic memory
        // cleanup can then forward the producer value and delete its temporary
        // store before address lowering obscures the equal source-level place.
        let left_block = function
            .blocks
            .get_mut(self.left_body.block)
            .ok_or_else(|| invalidated_plan("left body disappeared"))?;
        left_block.statements.splice(
            self.left_body.range.end..self.left_body.range.end,
            self.mapped_right_body,
        );

        let header = function
            .blocks
            .get_mut(self.left_header)
            .ok_or_else(|| invalidated_plan("left header disappeared during rewrite"))?;
        if replace_all_targets(&mut header.terminator, self.connector, self.final_exit) != 1 {
            return Err(invalidated_plan("left exit edge no longer unique"));
        }
        Ok(())
    }

    fn apply_versioned(
        self,
        function: &mut MirFunction,
        versioning: VersionedFusionRewrite,
    ) -> Result<(), CompileError> {
        let mut block_map = BlockMap::default();
        let first_new_block = function.blocks.next_id().raw();
        for (offset, (old_block, _)) in versioning.cloned_blocks.iter().enumerate() {
            block_map.insert(*old_block, appended_block_id(first_new_block, offset)?);
        }
        let fast_header = block_map
            .get_optional(self.left_header)
            .ok_or_else(|| invalidated_plan("versioned header is outside cloned region"))?;
        let empty_local_map = LocalMap::default();

        let mut clones = Vec::with_capacity(versioning.cloned_blocks.len());
        for (offset, (old_block, original)) in versioning.cloned_blocks.into_iter().enumerate() {
            let mut cloned = original;
            cloned.terminator = remap_terminator(&cloned.terminator, &block_map, &empty_local_map);
            if old_block == self.left_body.block {
                cloned.statements.splice(
                    self.left_body.range.end..self.left_body.range.end,
                    self.mapped_right_body.iter().cloned(),
                );
            }
            if old_block == self.left_header
                && replace_all_targets(&mut cloned.terminator, self.connector, self.final_exit) != 1
            {
                return Err(invalidated_plan(
                    "versioned fast exit edge is no longer unique",
                ));
            }
            let expected = appended_block_id(first_new_block, offset)?;
            clones.push((expected, cloned));
        }

        // All ID arithmetic, CFG remapping, body splicing, and exit validation
        // completed above. Mutations begin only after the complete fast clone
        // is known to be constructible.
        for (expected, cloned) in clones {
            let pushed = function.blocks.push(cloned);
            if pushed != expected {
                return Err(invalidated_plan("versioned block allocation order changed"));
            }
        }

        let condition = function.locals.push(LocalDecl {
            name: Some(".polyhedral.fusion.guard".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        let preheader = function
            .blocks
            .get_mut(versioning.preheader)
            .ok_or_else(|| invalidated_plan("versioning preheader disappeared during rewrite"))?;

        // PERF: The single dispatch is outside both nests. The fast clone
        // removes an entire producer/consumer loop phase whenever the exact
        // row-major injectivity guard succeeds; the original CFG remains the
        // zero-risk path for larger dynamic extents.
        preheader.statements.push(Statement::Assign {
            place: Place::Local(condition),
            rvalue: binary_i32(
                MirBinaryOp::Le,
                copy_local(versioning.guard.inner_bound()),
                const_i32(versioning.guard.max_extent()),
            ),
        });
        preheader.terminator = Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: self.left_header,
            true_target: fast_header,
        };
        Ok(())
    }
}

fn is_discardable_outer_preheader(function: &MirFunction, loop_: &ScopLoop) -> bool {
    let Some(block) = function.blocks.get(loop_.preheader()) else {
        return false;
    };
    if block.terminator != Terminator::Goto(loop_.header())
        || loop_.start_statement_index() != 0
        || block.statements.len() != 1
    {
        return false;
    }
    matches!(
        block.statements.first(),
        Some(Statement::Assign {
            place: Place::Local(local),
            ..
        }) if *local == loop_.iterator()
    )
}

fn appended_block_id(first: u32, offset: usize) -> Result<BasicBlockId, CompileError> {
    let offset = u32::try_from(offset)
        .map_err(|_| invalidated_plan("too many blocks in versioned fusion region"))?;
    first
        .checked_add(offset)
        .map(BasicBlockId::from_raw)
        .ok_or_else(|| invalidated_plan("versioned fusion block id overflow"))
}

fn body_slice(
    function: &MirFunction,
    region: &ScopRegion,
    inner: &crate::mir::analysis::polyhedral::scop::ScopLoop,
) -> Result<StatementSlice, Reject> {
    let [statement] = region.statements() else {
        return Err(Reject::BodyShape);
    };
    if statement.block() != inner.latch() {
        return Err(Reject::BodyShape);
    }
    let range = statement.statement_range();
    let update = inner.update_statement_range();
    let block = function
        .blocks
        .get(statement.block())
        .ok_or(Reject::BodyShape)?;
    if range.start != 0
        || range.end != update.start
        || update.end != block.statements.len()
        || range.is_empty()
    {
        return Err(Reject::BodyShape);
    }
    let original = block
        .statements
        .get(range.clone())
        .ok_or(Reject::BodyShape)?
        .to_vec();
    Ok(StatementSlice {
        block: statement.block(),
        range,
        original,
    })
}

fn validate_slice(function: &MirFunction, slice: &StatementSlice) -> Result<(), CompileError> {
    let current = function
        .blocks
        .get(slice.block)
        .and_then(|block| block.statements.get(slice.range.clone()))
        .ok_or_else(|| invalidated_plan("body statement slice disappeared"))?;
    if current != slice.original.as_slice() {
        return Err(invalidated_plan("body statement slice changed"));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum Reject {
    AmbiguousSuccessor,
    NotTwoDimensional,
    DomainMismatch,
    NotAdjacent,
    IteratorLiveOut,
    ScalarConflict,
    BodyShape,
    ControlShape,
    ConnectorEffects,
    GuardDomain,
    GuardMemoryConflict,
    GuardAddressShape,
    GuardPairResource,
    GuardNotProfitable,
    GuardGrowth,
    VersioningControlShape,
    OverlappingRewrite,
    NoMemoryRoundTrip,
    ProofScheduleResource,
    ProofScheduleContract,
    ProofDependenceResource,
    ProofDependenceContract,
    ProofDependenceUnknown,
    ProofIllegalSchedule,
    ProofLegalityUnknown,
    ProofLegalityContract,
}

impl Reject {
    const fn from_proof(reason: RegionProofReject) -> Self {
        match reason {
            RegionProofReject::ScheduleResourceLimit => Self::ProofScheduleResource,
            RegionProofReject::ScheduleContract => Self::ProofScheduleContract,
            RegionProofReject::DependenceResourceLimit => Self::ProofDependenceResource,
            RegionProofReject::DependenceContract => Self::ProofDependenceContract,
            RegionProofReject::DependenceUnknown => Self::ProofDependenceUnknown,
            RegionProofReject::IllegalSchedule => Self::ProofIllegalSchedule,
            RegionProofReject::LegalityUnknown => Self::ProofLegalityUnknown,
            RegionProofReject::LegalityContract => Self::ProofLegalityContract,
        }
    }

    const fn from_guard(reason: FusionVersioningReject) -> Self {
        match reason {
            FusionVersioningReject::Domain => Self::GuardDomain,
            FusionVersioningReject::MemoryConflict => Self::GuardMemoryConflict,
            FusionVersioningReject::AddressShape => Self::GuardAddressShape,
            FusionVersioningReject::PairCountOverflow => Self::GuardPairResource,
        }
    }
}

impl RejectReason for Reject {
    fn class(self) -> RejectClass {
        match self {
            Self::NoMemoryRoundTrip | Self::GuardNotProfitable | Self::GuardGrowth => {
                RejectClass::Profitability
            }
            _ => RejectClass::Capability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::AmbiguousSuccessor => "rejected_ambiguous_successor",
            Self::NotTwoDimensional => "rejected_not_two_dimensional",
            Self::DomainMismatch => "rejected_domain_mismatch",
            Self::NotAdjacent => "rejected_not_adjacent",
            Self::IteratorLiveOut => "rejected_iterator_live_out",
            Self::ScalarConflict => "rejected_scalar_conflict",
            Self::BodyShape => "rejected_body_shape",
            Self::ControlShape => "rejected_control_shape",
            Self::ConnectorEffects => "rejected_connector_effects",
            Self::GuardDomain => "rejected_guard_domain",
            Self::GuardMemoryConflict => "rejected_guard_memory_conflict",
            Self::GuardAddressShape => "rejected_guard_address_shape",
            Self::GuardPairResource => "rejected_guard_pair_resource",
            Self::GuardNotProfitable => "rejected_guard_not_profitable",
            Self::GuardGrowth => "rejected_guard_growth",
            Self::VersioningControlShape => "rejected_versioning_control_shape",
            Self::OverlappingRewrite => "rejected_overlapping_rewrite",
            Self::NoMemoryRoundTrip => "rejected_no_memory_round_trip",
            Self::ProofScheduleResource => "rejected_schedule_resource_limit",
            Self::ProofScheduleContract => "rejected_schedule_contract",
            Self::ProofDependenceResource => "rejected_dependence_resource_limit",
            Self::ProofDependenceContract => "rejected_dependence_contract",
            Self::ProofDependenceUnknown => "rejected_dependence_unknown",
            Self::ProofIllegalSchedule => "rejected_illegal_schedule",
            Self::ProofLegalityUnknown => "rejected_legality_unknown",
            Self::ProofLegalityContract => "rejected_legality_contract",
        }
    }
}

fn record_scop_rejection(counters: &mut PassCounters, reason: ScopReject, count: usize) {
    counters.add("regions_rejected_during_discovery", count);
    counters.add(scop_rejection_counter(reason), count);
}

const fn scop_rejection_counter(reason: ScopReject) -> &'static str {
    match reason {
        ScopReject::DuplicateLoopHeader => "rejected_scop_duplicate_loop_header",
        ScopReject::NonPerfectNest => "rejected_scop_non_perfect_nest",
        ScopReject::OverlappingLoop => "rejected_scop_overlapping_loop",
        ScopReject::ResidualCycle => "rejected_scop_residual_cycle",
        ScopReject::MissingGotoPreheader => "rejected_scop_missing_goto_preheader",
        ScopReject::NonGotoLatch => "rejected_scop_non_goto_latch",
        ScopReject::MultipleLoopExits => "rejected_scop_multiple_loop_exits",
        ScopReject::NonDedicatedExit => "rejected_scop_non_dedicated_exit",
        ScopReject::UnsupportedInternalControl => "rejected_scop_unsupported_internal_control",
        ScopReject::Call => "rejected_scop_call",
        ScopReject::UnreachableHeader => "rejected_scop_unreachable_header",
        ScopReject::MissingCountedInduction => "rejected_scop_missing_counted_induction",
        ScopReject::AmbiguousCountedInduction => "rejected_scop_ambiguous_counted_induction",
        ScopReject::UnsupportedInductionUpdate => "rejected_scop_unsupported_induction_update",
        ScopReject::NonMonotoneGuard => "rejected_scop_non_monotone_guard",
        ScopReject::NonAffineControl => "rejected_scop_non_affine_control",
        ScopReject::StructuralValueEscape => "rejected_scop_structural_value_escape",
        ScopReject::UnstableSymbol => "rejected_scop_unstable_symbol",
        ScopReject::RawStore => "rejected_scop_raw_store",
        ScopReject::ZeroInitialization => "rejected_scop_zero_initialization",
        ScopReject::AddressTaken => "rejected_scop_address_taken",
        ScopReject::MoveOperand => "rejected_scop_move_operand",
        ScopReject::PointerValue => "rejected_scop_pointer_value",
        ScopReject::UnknownMemoryBase => "rejected_scop_unknown_memory_base",
        ScopReject::NonAffineAccess => "rejected_scop_non_affine_access",
        ScopReject::EmptyRegion => "rejected_scop_empty_region",
        ScopReject::MissingExactReachDomain => "rejected_scop_missing_exact_reach_domain",
        ScopReject::PossibleI32Wrap => "rejected_scop_possible_i32_wrap",
        ScopReject::SolverUnknown => "rejected_scop_solver_unknown",
        ScopReject::RepresentationLimit => "rejected_scop_representation_limit",
    }
}

fn missing_analysis(name: &str) -> CompileError {
    CompileError::new(format!(
        "internal error: polyhedral fusion did not receive {name}"
    ))
}

fn invalidated_plan(reason: &str) -> CompileError {
    CompileError::new(format!(
        "internal error: polyhedral fusion plan was invalidated: {reason}"
    ))
}
