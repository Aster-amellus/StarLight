use std::collections::BTreeSet;
use std::ops::Range;

use crate::error::CompileError;
use crate::mir::analysis::polyhedral::scop::{
    PermutationControlSafety, ScopAnalysis, ScopLoop, ScopRegion, ScopReject,
};
use crate::mir::analysis::polyhedral::{
    PermutationLocalityReject, PermutationLocalitySummary, RegionProofReject, RegionProofSummary,
    assess_permutation_locality, enumerate_legal_permutations,
};
use crate::mir::core::visit::{visit_rvalue_locals, visit_statement_use_locals};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirFunction, MirProgram, Place, Rvalue, Statement, Terminator,
};

/// Permutes one exact, rectangular loop band when byte locality improves.
///
/// This code generator intentionally reuses only already-proven control
/// bundles. It does not synthesize bounds for triangular domains, and it treats
/// any incomplete exact dependence result as a rejection.
pub struct PolyhedralInterchange;

impl MirPass for PolyhedralInterchange {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "polyhedral-interchange",
            "STARLIGHT_DISABLE_POLYHEDRAL_INTERCHANGE",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut counters = PassCounters::default();
        let mut changed = false;

        for function in &mut program.functions {
            counters.inc("functions_seen");
            if let Err(reason) = ScopAnalysis::preflight(function) {
                counters.inc("regions_considered");
                record_scop_rejection(&mut counters, reason, 1);
                continue;
            }

            // PERF: LoopNest construction searches loop parents quadratically.
            // Build/cache only LoopInfo first and reject oversized functions
            // before requesting the complete polyhedral snapshot.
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

            // Every plan was built from the same immutable snapshot. Validate
            // all slots before the first write so a stale plan cannot leave a
            // function partially transformed. Pairwise-disjoint block sets
            // then keep later plans valid while earlier plans are applied.
            for candidate in &candidates {
                candidate.rewrite.validate(function)?;
            }
            for candidate in candidates {
                candidate.rewrite.apply(function)?;
                counters.inc("rewrites");
                counters.add("locality_accesses", candidate.locality_accesses);
                counters.add(
                    "locality_materially_improved_accesses",
                    candidate.materially_improved_accesses,
                );
                counters.add("dependence_pairs_analyzed", candidate.proof.access_pairs());
                counters.add(
                    "dependence_relations_proven_nonempty",
                    candidate.proof.dependence_relations(),
                );
                counters.add("schedule_work_units", candidate.proof.schedule_work());
                changed = true;
            }
        }

        counters.record(self.info().name, ctx);
        Ok(ChangeSet::scalar_values().preserved_if(changed))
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

struct PlannedInterchange {
    rewrite: BandPermutationRewrite,
    proof: RegionProofSummary,
    locality_accesses: usize,
    materially_improved_accesses: usize,
}

fn plan_function(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<Vec<PlannedInterchange>, CompileError> {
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

    let mut candidates = Vec::new();
    let mut claimed_blocks = BTreeSet::new();
    for region in analysis.regions() {
        counters.inc("candidates_considered");
        match plan_region(function, region, counters) {
            Ok(candidate) => {
                let touched_blocks = candidate.rewrite.touched_blocks();
                if touched_blocks
                    .iter()
                    .any(|block| claimed_blocks.contains(block))
                {
                    counters.reject(Reject::OverlappingRewrite);
                    continue;
                }
                claimed_blocks.extend(touched_blocks);
                candidates.push(candidate);
            }
            Err(reason) => counters.reject(reason),
        }
    }
    Ok(candidates)
}

fn plan_region(
    function: &MirFunction,
    region: &ScopRegion,
    counters: &mut PassCounters,
) -> Result<PlannedInterchange, Reject> {
    let loops = region
        .whole_perfect_band()
        .ok_or(Reject::NonWholePerfectBand)?;
    if !(2..=3).contains(&loops.len()) {
        return Err(Reject::NotTwoLoops);
    }
    if region.live_outs().iter().any(|local| {
        loops
            .iter()
            .any(|counted_loop| *local == counted_loop.iterator())
    }) {
        return Err(Reject::IteratorLiveOut);
    }
    if loops.iter().enumerate().any(|(left_index, left)| {
        loops
            .iter()
            .enumerate()
            .any(|(right_index, right)| left_index != right_index && left.control_depends_on(right))
    }) {
        return Err(Reject::NonRectangular);
    }
    let Some(first) = loops.first() else {
        return Err(Reject::NotTwoLoops);
    };
    if loops
        .iter()
        .any(|counted_loop| counted_loop.continue_when_true() != first.continue_when_true())
    {
        return Err(Reject::ControlPolarity);
    }
    for counted_loop in loops {
        match counted_loop.permutation_control_safety() {
            PermutationControlSafety::Proven => {}
            PermutationControlSafety::PossibleWrap => return Err(Reject::ControlMayWrap),
            PermutationControlSafety::Incomplete => return Err(Reject::ControlSafetyUnknown),
        }
    }

    // Capture the complete bundle shape before spending exact solver work. The
    // shape is independent of the selected permutation, so one validation is
    // sufficient for all legal candidates.
    let rewrite = BandPermutationRewrite::capture(function, region)?;
    let candidates = enumerate_legal_permutations(region).map_err(Reject::from_proof)?;
    counters.add("schedule_permutations_considered", candidates.considered());
    counters.add(
        "schedule_permutations_illegal",
        candidates.rejected_illegal(),
    );
    let legal_candidates = candidates.candidate_orders().len();
    counters.add("schedule_permutations_legal", legal_candidates);
    if legal_candidates == 0 {
        return Err(Reject::ProofIllegalSchedule);
    }

    let mut best: Option<(Vec<usize>, PermutationLocalitySummary)> = None;
    let mut first_locality_reject = None;
    for order in candidates.candidate_orders() {
        match assess_permutation_locality(region, order) {
            Ok(locality) => {
                counters.inc("schedule_permutations_profitable");
                let replace = best.as_ref().is_none_or(|(_, current)| {
                    locality.materially_improved_accesses() > current.materially_improved_accesses()
                        || (locality.materially_improved_accesses()
                            == current.materially_improved_accesses()
                            && locality.stride_signature() < current.stride_signature())
                });
                if replace {
                    best = Some((order.to_vec(), locality));
                }
            }
            Err(reason) => {
                counters.inc("schedule_permutations_rejected_profitability");
                first_locality_reject.get_or_insert(reason);
            }
        }
    }
    let Some((order, locality)) = best else {
        return Err(Reject::from_locality(
            first_locality_reject.unwrap_or(PermutationLocalityReject::NoMaterialImprovement),
        ));
    };
    let proof = candidates.proof();
    let rewrite = rewrite.with_order(&order)?;
    Ok(PlannedInterchange {
        rewrite,
        proof,
        locality_accesses: locality.accesses(),
        materially_improved_accesses: locality.materially_improved_accesses(),
    })
}

#[derive(Clone)]
struct StatementSlot {
    block: BasicBlockId,
    index: usize,
    original: Statement,
}

#[derive(Clone)]
struct StatementSlice {
    block: BasicBlockId,
    range: Range<usize>,
    original: Vec<Statement>,
}

struct ControlBundle {
    start: StatementSlot,
    guard: StatementSlot,
    update: StatementSlice,
}

struct BandPermutationRewrite {
    levels: Vec<ControlBundle>,
    /// At target nesting level `d`, install the original control bundle from
    /// `order[d]`. This matches SchedulePermutation's new-to-old convention.
    order: Vec<usize>,
}

impl BandPermutationRewrite {
    fn capture(function: &MirFunction, region: &ScopRegion) -> Result<Self, Reject> {
        let loops = region
            .whole_perfect_band()
            .ok_or(Reject::NonWholePerfectBand)?;
        if loops.len() < 2 {
            return Err(Reject::NotTwoLoops);
        }

        let touched_blocks = loops
            .iter()
            .flat_map(|counted_loop| {
                [
                    counted_loop.preheader(),
                    counted_loop.header(),
                    counted_loop.latch(),
                ]
            })
            .collect::<BTreeSet<_>>();
        if touched_blocks.len() != loops.len().saturating_mul(3) {
            return Err(Reject::ControlBlocks);
        }

        let iterators = loops
            .iter()
            .map(ScopLoop::iterator)
            .collect::<BTreeSet<_>>();
        let root = loops.first().ok_or(Reject::NotTwoLoops)?;
        let root_preheader = function
            .blocks
            .get(root.preheader())
            .ok_or(Reject::ControlBlocks)?;
        for (index, statement) in root_preheader.statements.iter().enumerate() {
            if index == root.start_statement_index() {
                continue;
            }
            let mut touches_iterator =
                statement_defined_local(statement).is_some_and(|local| iterators.contains(&local));
            visit_statement_use_locals(statement, &mut |local| {
                touches_iterator |= iterators.contains(&local);
            });
            if touches_iterator {
                return Err(Reject::RootPreheaderIteratorEffect);
            }
        }

        let symbols = region
            .symbols()
            .iter()
            .map(|symbol| symbol.local())
            .collect::<BTreeSet<_>>();
        let explicitly_defined = explicitly_defined_locals(function);
        let mut levels = Vec::with_capacity(loops.len());
        for (depth, counted_loop) in loops.iter().enumerate() {
            let start = start_slot(function, counted_loop)?;
            let guard = guard_slot(function, counted_loop)?;
            let update = update_slice(function, counted_loop)?;

            // Every nested preheader is a pure loop-entry block. The root
            // preheader may also contain invariant setup and is modified only
            // at its exact iterator-start slot.
            if depth != 0 {
                let preheader = function
                    .blocks
                    .get(counted_loop.preheader())
                    .ok_or(Reject::ControlBlocks)?;
                if counted_loop.start_statement_index() != 0 || preheader.statements.len() != 1 {
                    return Err(Reject::StartShape);
                }
            }

            let header = function
                .blocks
                .get(counted_loop.header())
                .ok_or(Reject::ControlBlocks)?;
            let guard_range = counted_loop.guard_statement_range();
            if guard_range.start != 0
                || guard_range.end != header.statements.len()
                || counted_loop.guard_statement_index() != 0
            {
                return Err(Reject::GuardShape);
            }

            let latch = function
                .blocks
                .get(counted_loop.latch())
                .ok_or(Reject::ControlBlocks)?;
            if update.range.end != latch.statements.len() {
                return Err(Reject::InnerLatchShape);
            }
            if depth + 1 != loops.len() && update.range.start != 0 {
                return Err(Reject::OuterLatchShape);
            }

            if !start_inputs_available(function, &start, &explicitly_defined)
                || !guard_inputs_available(&guard, counted_loop.iterator(), &symbols)
            {
                return Err(Reject::ControlUnavailable);
            }
            levels.push(ControlBundle {
                start,
                guard,
                update,
            });
        }

        Ok(Self {
            levels,
            order: Vec::new(),
        })
    }

    fn with_order(mut self, order: &[usize]) -> Result<Self, Reject> {
        if order.len() != self.levels.len() {
            return Err(Reject::ControlBlocks);
        }
        let mut seen = BTreeSet::new();
        if order
            .iter()
            .any(|source_level| *source_level >= self.levels.len() || !seen.insert(*source_level))
        {
            return Err(Reject::ControlBlocks);
        }
        self.order.extend_from_slice(order);
        Ok(self)
    }

    fn apply(self, function: &mut MirFunction) -> Result<(), CompileError> {
        self.validate(function)?;

        // Clone every source view before the first write. This makes an
        // arbitrary cycle in the permutation transactional rather than
        // accidentally reading a bundle already installed at another level.
        let mut starts = Vec::with_capacity(self.levels.len());
        let mut guards = Vec::with_capacity(self.levels.len());
        let mut updates = Vec::with_capacity(self.levels.len());
        for source_level in &self.order {
            let source = self
                .levels
                .get(*source_level)
                .ok_or_else(|| invalidated_plan("permutation source disappeared"))?;
            starts.push(source.start.original.clone());
            guards.push(assignment_rvalue(&source.guard.original)?.clone());
            updates.push(source.update.original.clone());
        }

        // PERF: strict rectangular bands need no new CFG, locals, guards, or
        // remainder path. Reusing the canonical nest keeps code size and
        // register pressure flat while selecting the proven inner byte stride.
        for (target, replacement) in self.levels.iter().zip(starts) {
            replace_statement(function, &target.start, replacement)?;
        }
        for (target, replacement) in self.levels.iter().zip(guards) {
            replace_assignment_rvalue(function, &target.guard, replacement)?;
        }
        for (target, replacement) in self.levels.iter().zip(updates) {
            replace_statement_slice(function, &target.update, replacement)?;
        }
        Ok(())
    }

    fn touched_blocks(&self) -> Vec<BasicBlockId> {
        self.levels
            .iter()
            .flat_map(|level| [level.start.block, level.guard.block, level.update.block])
            .collect()
    }

    fn validate(&self, function: &MirFunction) -> Result<(), CompileError> {
        for level in &self.levels {
            for slot in [&level.start, &level.guard] {
                let current = function
                    .blocks
                    .get(slot.block)
                    .and_then(|block| block.statements.get(slot.index))
                    .ok_or_else(|| invalidated_plan("statement slot disappeared"))?;
                if current != &slot.original {
                    return Err(invalidated_plan("statement slot changed"));
                }
            }
            let slice = &level.update;
            let current = function
                .blocks
                .get(slice.block)
                .and_then(|block| block.statements.get(slice.range.clone()))
                .ok_or_else(|| invalidated_plan("statement slice disappeared"))?;
            if current != slice.original.as_slice() {
                return Err(invalidated_plan("statement slice changed"));
            }
        }
        Ok(())
    }
}

fn start_slot(function: &MirFunction, counted_loop: &ScopLoop) -> Result<StatementSlot, Reject> {
    let slot = statement_slot(
        function,
        counted_loop.preheader(),
        counted_loop.start_statement_index(),
        Reject::StartShape,
    )?;
    if !matches!(
        &slot.original,
        Statement::Assign {
            place: Place::Local(destination),
            ..
        } if *destination == counted_loop.iterator()
    ) {
        return Err(Reject::StartShape);
    }
    Ok(slot)
}

fn guard_slot(function: &MirFunction, counted_loop: &ScopLoop) -> Result<StatementSlot, Reject> {
    let slot = statement_slot(
        function,
        counted_loop.header(),
        counted_loop.guard_statement_index(),
        Reject::GuardShape,
    )?;
    if !matches!(&slot.original, Statement::Assign { .. }) {
        return Err(Reject::GuardShape);
    }
    Ok(slot)
}

fn update_slice(function: &MirFunction, counted_loop: &ScopLoop) -> Result<StatementSlice, Reject> {
    let range = counted_loop.update_statement_range();
    if range.is_empty() {
        return Err(Reject::InnerLatchShape);
    }
    let original = function
        .blocks
        .get(counted_loop.latch())
        .and_then(|block| block.statements.get(range.clone()))
        .ok_or(Reject::InnerLatchShape)?
        .to_vec();
    Ok(StatementSlice {
        block: counted_loop.latch(),
        range,
        original,
    })
}

fn statement_slot(
    function: &MirFunction,
    block: BasicBlockId,
    index: usize,
    reject: Reject,
) -> Result<StatementSlot, Reject> {
    let original = function
        .blocks
        .get(block)
        .and_then(|body| body.statements.get(index))
        .ok_or(reject)?
        .clone();
    Ok(StatementSlot {
        block,
        index,
        original,
    })
}

fn statement_defined_local(statement: &Statement) -> Option<LocalId> {
    match statement {
        Statement::Assign {
            place: Place::Local(local),
            ..
        }
        | Statement::ZeroInit {
            place: Place::Local(local),
            ..
        } => Some(*local),
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => None,
    }
}

fn start_inputs_available(
    function: &MirFunction,
    slot: &StatementSlot,
    explicitly_defined: &BTreeSet<LocalId>,
) -> bool {
    let Statement::Assign { rvalue, .. } = &slot.original else {
        return false;
    };
    let mut available = true;
    visit_rvalue_locals(rvalue, &mut |local| {
        // A start can move as early as the root start slot. Only an untouched
        // incoming parameter has the same reaching value at every possible
        // target preheader. In particular, LocalKind::Param does not imply
        // immutability: SysY parameters are ordinary assignable MIR locals.
        available &= !explicitly_defined.contains(&local)
            && function
                .locals
                .get(local)
                .is_some_and(|declaration| declaration.kind == LocalKind::Param);
    });
    available
}

fn guard_inputs_available(
    slot: &StatementSlot,
    iterator: LocalId,
    stable_inputs: &BTreeSet<LocalId>,
) -> bool {
    let Statement::Assign { rvalue, .. } = &slot.original else {
        return false;
    };
    let mut available = true;
    visit_rvalue_locals(rvalue, &mut |local| {
        if local == iterator {
            return;
        }
        // SCoP discovery has checked that each symbol reaches and remains
        // stable throughout the region. A raw Param classification is not a
        // substitute because parameters can be assigned in MIR.
        available &= stable_inputs.contains(&local);
    });
    available
}

fn explicitly_defined_locals(function: &MirFunction) -> BTreeSet<LocalId> {
    let mut definitions = BTreeSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Some(local) = statement_defined_local(statement) {
                definitions.insert(local);
            }
        }
        if let Terminator::Call {
            destination: Some(Place::Local(local)),
            ..
        } = &block.terminator
        {
            definitions.insert(*local);
        }
    }
    definitions
}

fn assignment_rvalue(statement: &Statement) -> Result<&Rvalue, CompileError> {
    let Statement::Assign { rvalue, .. } = statement else {
        return Err(invalidated_plan("guard is no longer an assignment"));
    };
    Ok(rvalue)
}

fn replace_statement(
    function: &mut MirFunction,
    slot: &StatementSlot,
    replacement: Statement,
) -> Result<(), CompileError> {
    let current = function
        .blocks
        .get_mut(slot.block)
        .and_then(|block| block.statements.get_mut(slot.index))
        .ok_or_else(|| invalidated_plan("statement slot disappeared during rewrite"))?;
    *current = replacement;
    Ok(())
}

fn replace_assignment_rvalue(
    function: &mut MirFunction,
    slot: &StatementSlot,
    replacement: Rvalue,
) -> Result<(), CompileError> {
    let statement = function
        .blocks
        .get_mut(slot.block)
        .and_then(|block| block.statements.get_mut(slot.index))
        .ok_or_else(|| invalidated_plan("guard slot disappeared during rewrite"))?;
    let Statement::Assign { rvalue, .. } = statement else {
        return Err(invalidated_plan("guard changed during rewrite"));
    };
    *rvalue = replacement;
    Ok(())
}

fn replace_statement_slice(
    function: &mut MirFunction,
    slice: &StatementSlice,
    replacement: Vec<Statement>,
) -> Result<(), CompileError> {
    let block = function
        .blocks
        .get_mut(slice.block)
        .ok_or_else(|| invalidated_plan("latch disappeared during rewrite"))?;
    if slice.range.start > slice.range.end || slice.range.end > block.statements.len() {
        return Err(invalidated_plan("latch slice changed during rewrite"));
    }
    block.statements.splice(slice.range.clone(), replacement);
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum Reject {
    NonWholePerfectBand,
    NotTwoLoops,
    IteratorLiveOut,
    NonRectangular,
    ControlPolarity,
    ControlMayWrap,
    ControlSafetyUnknown,
    ControlBlocks,
    RootPreheaderIteratorEffect,
    StartShape,
    GuardShape,
    OuterLatchShape,
    InnerLatchShape,
    ControlUnavailable,
    OverlappingRewrite,
    LocalityScalarEffect,
    LocalityCoefficient,
    LocalityWorsens,
    LocalityNoMaterialImprovement,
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
    const fn from_locality(reason: PermutationLocalityReject) -> Self {
        match reason {
            PermutationLocalityReject::InvalidPermutation => Self::ProofScheduleContract,
            PermutationLocalityReject::ScalarEffect => Self::LocalityScalarEffect,
            PermutationLocalityReject::CoefficientOutOfRange => Self::LocalityCoefficient,
            PermutationLocalityReject::AccessWorsens => Self::LocalityWorsens,
            PermutationLocalityReject::NoMaterialImprovement => Self::LocalityNoMaterialImprovement,
        }
    }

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
}

impl RejectReason for Reject {
    fn class(self) -> RejectClass {
        match self {
            Self::LocalityWorsens | Self::LocalityNoMaterialImprovement => {
                RejectClass::Profitability
            }
            _ => RejectClass::Capability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::NonWholePerfectBand => "rejected_non_whole_perfect_band",
            Self::NotTwoLoops => "rejected_not_two_loops",
            Self::IteratorLiveOut => "rejected_iterator_live_out",
            Self::NonRectangular => "rejected_non_rectangular",
            Self::ControlPolarity => "rejected_control_polarity",
            Self::ControlMayWrap => "rejected_permuted_control_may_wrap",
            Self::ControlSafetyUnknown => "rejected_permuted_control_safety_unknown",
            Self::ControlBlocks => "rejected_control_blocks",
            Self::RootPreheaderIteratorEffect => "rejected_root_preheader_iterator_effect",
            Self::StartShape => "rejected_start_shape",
            Self::GuardShape => "rejected_guard_shape",
            Self::OuterLatchShape => "rejected_outer_latch_shape",
            Self::InnerLatchShape => "rejected_inner_latch_shape",
            Self::ControlUnavailable => "rejected_control_unavailable",
            Self::OverlappingRewrite => "rejected_overlapping_rewrite",
            Self::LocalityScalarEffect => "rejected_locality_scalar_effect",
            Self::LocalityCoefficient => "rejected_locality_coefficient",
            Self::LocalityWorsens => "rejected_locality_worsens",
            Self::LocalityNoMaterialImprovement => "rejected_no_material_locality_gain",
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
        "internal error: polyhedral interchange did not receive {name}"
    ))
}

fn invalidated_plan(reason: &str) -> CompileError {
    CompileError::new(format!(
        "internal error: polyhedral interchange plan was invalidated: {reason}"
    ))
}

#[cfg(test)]
mod tests {
    use crate::build_mir;
    use crate::mir::analysis::polyhedral::scop::{ScopAnalysis, ScopComparison};
    use crate::mir::dump_mir;
    use crate::mir::passes::cfg::SimplifyCfg;
    use crate::mir::passes::copy_prop::CopyProp;
    use crate::mir::passes::loop_simplify::LoopSimplify;
    use crate::mir::passes::scalar_canonicalization::ScalarCanonicalization;
    use crate::mir::verify_mir_program;

    use super::*;

    #[test]
    fn interchanges_rectangular_nest_seen_at_real_pipeline_position() {
        let mut program = prepared_program(
            r#"
            int A[32][32];
            int B[32][32];
            int main() {
                int i = 2;
                while (i <= 18) {
                    int j = 3;
                    while (j < 29) {
                        B[j][i] = A[j][i] + 1;
                        j = j + 2;
                    }
                    i = i + 1;
                }
                return B[27][18];
            }
            "#,
        );
        let before = dump_mir(&program);
        let before_blocks = program
            .functions
            .iter()
            .map(|f| f.blocks.len())
            .sum::<usize>();
        let before_locals = program
            .functions
            .iter()
            .map(|f| f.locals.len())
            .sum::<usize>();
        let before_order = iterator_names(&program);
        assert_eq!(before_order, vec!["i".to_string(), "j".to_string()]);
        assert!(has_guard_copy_suffix(&program));

        let (ctx, preserved) = run_interchange(&mut program);

        assert!(
            matches!(preserved, PreservedAnalyses::Some(_)),
            "unexpected pass result: {preserved:?}\n{:#?}",
            ctx.stats
        );
        assert_eq!(ctx.stats.counter("polyhedral-interchange", "rewrites"), 1);
        assert!(
            ctx.stats.counter(
                "polyhedral-interchange",
                "locality_materially_improved_accesses"
            ) >= 2
        );
        assert!(
            ctx.stats
                .counter("polyhedral-interchange", "dependence_pairs_analyzed")
                > 0
        );
        assert_ne!(dump_mir(&program), before);
        assert_eq!(
            program
                .functions
                .iter()
                .map(|f| f.blocks.len())
                .sum::<usize>(),
            before_blocks
        );
        assert_eq!(
            program
                .functions
                .iter()
                .map(|f| f.locals.len())
                .sum::<usize>(),
            before_locals
        );
        assert_eq!(
            iterator_names(&program),
            vec!["j".to_string(), "i".to_string()]
        );
        assert_swapped_asymmetric_control(&program);
        assert_verified(&program);

        let once = dump_mir(&program);
        let (second_ctx, second_preserved) = run_interchange(&mut program);
        assert_eq!(second_preserved, PreservedAnalyses::All);
        assert_eq!(
            second_ctx
                .stats
                .counter("polyhedral-interchange", "rewrites"),
            0
        );
        assert_eq!(dump_mir(&program), once);
    }

    #[test]
    fn permutes_three_dimensional_band_to_unit_stride_inner_loop() {
        let mut program = prepared_program(
            r#"
            int A[8][8][8];
            int B[8][8][8];
            int main() {
                int i = 0;
                while (i < 8) {
                    int j = 0;
                    while (j < 8) {
                        int k = 0;
                        while (k < 8) {
                            B[k][j][i] = A[k][j][i] + 1;
                            k = k + 1;
                        }
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return B[7][7][7];
            }
            "#,
        );
        let before = dump_mir(&program);
        let before_blocks = program.functions[0].blocks.len();
        let before_locals = program.functions[0].locals.len();
        assert_eq!(iterator_names(&program), vec!["i", "j", "k"]);

        let (ctx, preserved) = run_interchange(&mut program);

        assert!(matches!(preserved, PreservedAnalyses::Some(_)));
        assert_eq!(ctx.stats.counter("polyhedral-interchange", "rewrites"), 1);
        assert_eq!(
            ctx.stats
                .counter("polyhedral-interchange", "schedule_permutations_considered"),
            5
        );
        assert_eq!(
            ctx.stats
                .counter("polyhedral-interchange", "schedule_permutations_legal"),
            5
        );
        assert_eq!(iterator_names(&program), vec!["k", "j", "i"]);
        assert_ne!(dump_mir(&program), before);
        assert_eq!(program.functions[0].blocks.len(), before_blocks);
        assert_eq!(program.functions[0].locals.len(), before_locals);
        assert_verified(&program);

        let once = dump_mir(&program);
        let (second_ctx, second_preserved) = run_interchange(&mut program);
        assert_eq!(second_preserved, PreservedAnalyses::All);
        assert_eq!(
            second_ctx
                .stats
                .counter("polyhedral-interchange", "rewrites"),
            0
        );
        assert_eq!(dump_mir(&program), once);
    }

    #[test]
    fn exact_dependence_rejects_direction_reversing_interchange() {
        let mut program = prepared_program(
            r#"
            int A[32][32];
            int main() {
                int i = 1;
                while (i < 31) {
                    int j = 1;
                    while (j < 31) {
                        A[j][i] = A[j + 1][i - 1] + 1;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return A[30][30];
            }
            "#,
        );
        let before = dump_mir(&program);

        let (ctx, preserved) = run_interchange(&mut program);

        assert_eq!(preserved, PreservedAnalyses::All);
        assert_eq!(ctx.stats.counter("polyhedral-interchange", "rewrites"), 0);
        assert_eq!(
            ctx.stats
                .counter("polyhedral-interchange", "rejected_illegal_schedule"),
            1
        );
        assert_eq!(dump_mir(&program), before);
        assert_verified(&program);
    }

    #[test]
    fn zero_trip_outer_does_not_expose_vacuous_inner_no_wrap_proof() {
        let mut program = prepared_program(
            r#"
            int A[128][128];
            int B[128][128];
            int main(int m) {
                int i = m;
                while (i < 100) {
                    int j = 0;
                    while (j <= m) {
                        B[j][i] = A[j][i] + 1;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return 0;
            }
            "#,
        );
        let before = dump_mir(&program);

        let (ctx, preserved) = run_interchange(&mut program);

        assert_eq!(preserved, PreservedAnalyses::All);
        assert_eq!(ctx.stats.counter("polyhedral-interchange", "rewrites"), 0);
        assert_eq!(
            ctx.stats.counter(
                "polyhedral-interchange",
                "rejected_permuted_control_may_wrap"
            ),
            1
        );
        assert_eq!(
            ctx.stats
                .counter("polyhedral-interchange", "schedule_permutations_considered"),
            0
        );
        assert_eq!(dump_mir(&program), before);
        assert_verified(&program);
    }

    #[test]
    fn root_preheader_iterator_use_blocks_control_bundle_motion() {
        let mut program = prepared_program(
            r#"
            int A[32][32];
            int B[32][32];
            int main() {
                int i = 0;
                while (i < 32) {
                    int j = 0;
                    while (j < 32) {
                        B[j][i] = A[j][i] + 1;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return B[31][31];
            }
            "#,
        );
        let (preheader, start_index, iterator, scratch) = {
            let function = &program.functions[0];
            let analysis = ScopAnalysis::new(function);
            let Some(region) = analysis.regions().first() else {
                panic!("preheader fixture has no accepted SCoP");
            };
            let Some(root) = region.loops().first() else {
                panic!("preheader fixture has no root loop");
            };
            let Some(Statement::Assign {
                place: Place::Local(scratch),
                ..
            }) = function
                .blocks
                .get(root.header())
                .and_then(|block| block.statements.get(root.guard_statement_index()))
            else {
                panic!("preheader fixture has no scalar guard destination");
            };
            (
                root.preheader(),
                root.start_statement_index(),
                root.iterator(),
                *scratch,
            )
        };
        let Some(preheader_block) = program.functions[0].blocks.get_mut(preheader) else {
            panic!("preheader fixture lost its root preheader");
        };
        preheader_block.statements.insert(
            start_index + 1,
            Statement::Assign {
                place: Place::Local(scratch),
                rvalue: Rvalue::Use(crate::mir::Operand::Copy(Box::new(Place::Local(iterator)))),
            },
        );
        let before = dump_mir(&program);

        let (ctx, preserved) = run_interchange(&mut program);

        assert_eq!(preserved, PreservedAnalyses::All);
        assert_eq!(ctx.stats.counter("polyhedral-interchange", "rewrites"), 0);
        assert_eq!(
            ctx.stats.counter(
                "polyhedral-interchange",
                "rejected_root_preheader_iterator_effect"
            ),
            1
        );
        assert_eq!(dump_mir(&program), before);
        assert_verified(&program);
    }

    #[test]
    fn reassigned_parameter_cannot_cross_a_loop_start_slot() {
        let mut program = prepared_program(
            r#"
            int A[16][16];
            int B[16][16];
            int main(int p) {
                int i = p;
                p = 0;
                while (i < 16) {
                    int j = p;
                    while (j < 16) {
                        B[j][i] = A[j][i] + 1;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return B[15][15];
            }
            "#,
        );
        let before = dump_mir(&program);

        let (ctx, preserved) = run_interchange(&mut program);

        assert_eq!(preserved, PreservedAnalyses::All);
        assert_eq!(ctx.stats.counter("polyhedral-interchange", "rewrites"), 0);
        assert_eq!(
            ctx.stats
                .counter("polyhedral-interchange", "rejected_control_unavailable"),
            1
        );
        assert_eq!(dump_mir(&program), before);
        assert_verified(&program);
    }

    #[test]
    fn triangular_domain_is_not_lowered_by_bundle_swap() {
        let mut program = prepared_program(
            r#"
            int A[32][32];
            int B[32][32];
            int main() {
                int i = 1;
                while (i < 32) {
                    int j = 1;
                    while (j < i) {
                        B[j][i] = A[j][i] + 1;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return B[30][31];
            }
            "#,
        );
        let before = dump_mir(&program);

        let (ctx, preserved) = run_interchange(&mut program);

        assert_eq!(preserved, PreservedAnalyses::All);
        assert_eq!(ctx.stats.counter("polyhedral-interchange", "rewrites"), 0);
        assert_eq!(
            ctx.stats
                .counter("polyhedral-interchange", "rejected_non_rectangular"),
            1
        );
        assert_eq!(
            ctx.stats
                .counter("polyhedral-interchange", "rejected_illegal_schedule"),
            0
        );
        assert_eq!(dump_mir(&program), before);
        assert_verified(&program);
    }

    fn prepared_program(source: &str) -> MirProgram {
        let mut program = match build_mir(source) {
            Ok(program) => program,
            Err(error) => panic!("failed to build polyhedral fixture: {error}"),
        };
        run_preparation_pass(&mut program, &mut SimplifyCfg);
        run_preparation_pass(&mut program, &mut ScalarCanonicalization);
        run_preparation_pass(&mut program, &mut CopyProp);
        run_preparation_pass(&mut program, &mut SimplifyCfg);
        run_preparation_pass(&mut program, &mut LoopSimplify);
        // Deliberately do not run DeadTempElim. The production loop group sees
        // a compare -> bool-copy suffix here, and the test must exercise that
        // actual shape rather than a stronger synthetic canonical form.
        program
    }

    fn run_preparation_pass(program: &mut MirProgram, pass: &mut dyn MirPass) {
        if let Err(error) = pass.run(program) {
            panic!("failed to prepare polyhedral fixture: {error}");
        }
    }

    fn run_interchange(program: &mut MirProgram) -> (MirPassContext, PreservedAnalyses) {
        let mut ctx = MirPassContext::default();
        let mut pass = PolyhedralInterchange;
        let preserved = match pass.run_with_context(program, &mut ctx) {
            Ok(preserved) => preserved,
            Err(error) => panic!("polyhedral interchange failed: {error}"),
        };
        (ctx, preserved)
    }

    fn iterator_names(program: &MirProgram) -> Vec<String> {
        let Some(function) = program.functions.first() else {
            panic!("polyhedral fixture has no function");
        };
        let analysis = ScopAnalysis::new(function);
        let Some(region) = analysis.regions().first() else {
            panic!(
                "polyhedral fixture has no accepted SCoP: {:#?}\n{}",
                analysis.statistics(),
                dump_mir(program)
            );
        };
        region
            .loops()
            .iter()
            .map(|counted_loop| {
                function
                    .locals
                    .get(counted_loop.iterator())
                    .and_then(|declaration| declaration.name.clone())
                    .unwrap_or_else(|| "<unnamed>".to_string())
            })
            .collect()
    }

    fn has_guard_copy_suffix(program: &MirProgram) -> bool {
        let Some(function) = program.functions.first() else {
            return false;
        };
        let analysis = ScopAnalysis::new(function);
        analysis.regions().iter().any(|region| {
            region
                .loops()
                .iter()
                .any(|counted_loop| counted_loop.guard_statement_range().len() > 1)
        })
    }

    fn assert_swapped_asymmetric_control(program: &MirProgram) {
        let Some(function) = program.functions.first() else {
            panic!("polyhedral fixture has no function");
        };
        let analysis = ScopAnalysis::new(function);
        let Some(region) = analysis.regions().first() else {
            panic!("polyhedral fixture has no accepted SCoP");
        };
        let [outer, inner] = region.loops() else {
            panic!("polyhedral fixture no longer has exactly two loops");
        };

        assert_eq!(outer.start().constant_term().to_i128(), Some(3));
        assert_eq!(outer.bound().constant_term().to_i128(), Some(29));
        assert_eq!(outer.step(), 2);
        assert_eq!(outer.comparison(), ScopComparison::LessThan);
        assert_eq!(inner.start().constant_term().to_i128(), Some(2));
        assert_eq!(inner.bound().constant_term().to_i128(), Some(18));
        assert_eq!(inner.step(), 1);
        assert_eq!(inner.comparison(), ScopComparison::LessEqual);
    }

    fn assert_verified(program: &MirProgram) {
        if let Err(error) = verify_mir_program(program) {
            panic!("polyhedral fixture failed MIR verification: {error}");
        }
    }
}
