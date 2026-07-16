use std::collections::BTreeSet;
use std::ops::Range;

use crate::error::CompileError;
use crate::mir::analysis::polyhedral::scop::{ScopAnalysis, ScopLoop, ScopRegion, ScopReject};
use crate::mir::analysis::polyhedral::{
    InterchangeLocalityReject, RegionProofReject, RegionProofSummary, assess_interchange_locality,
    prove_interchange_region,
};
use crate::mir::core::visit::visit_rvalue_locals;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirFunction, MirProgram, Place, Rvalue, Statement,
};

/// Interchanges one exact, rectangular two-loop SCoP when byte locality improves.
///
/// The first production code generator intentionally swaps only already-proven
/// control bundles. It does not synthesize bounds for triangular domains and it
/// treats any incomplete exact dependence result as a rejection.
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
    rewrite: InterchangeRewrite,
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
        match plan_region(function, region) {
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

fn plan_region(function: &MirFunction, region: &ScopRegion) -> Result<PlannedInterchange, Reject> {
    let [outer, inner] = region.loops() else {
        return Err(Reject::NotTwoLoops);
    };
    if region
        .live_outs()
        .iter()
        .any(|local| *local == outer.iterator() || *local == inner.iterator())
    {
        return Err(Reject::IteratorLiveOut);
    }
    if inner.control_depends_on(outer) {
        return Err(Reject::NonRectangular);
    }
    if outer.continue_when_true() != inner.continue_when_true() {
        return Err(Reject::ControlPolarity);
    }

    let rewrite = InterchangeRewrite::new(function, outer, inner)?;
    let locality = assess_interchange_locality(region).map_err(Reject::from_locality)?;
    let proof = prove_interchange_region(region).map_err(Reject::from_proof)?;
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

struct InterchangeRewrite {
    outer_start: StatementSlot,
    inner_start: StatementSlot,
    outer_guard: StatementSlot,
    inner_guard: StatementSlot,
    outer_update: StatementSlice,
    inner_update: StatementSlice,
}

impl InterchangeRewrite {
    fn new(function: &MirFunction, outer: &ScopLoop, inner: &ScopLoop) -> Result<Self, Reject> {
        let touched_blocks = [
            outer.preheader(),
            inner.preheader(),
            outer.header(),
            inner.header(),
            outer.latch(),
            inner.latch(),
        ]
        .into_iter()
        .collect::<BTreeSet<_>>();
        if touched_blocks.len() != 6 {
            return Err(Reject::ControlBlocks);
        }

        let outer_start = start_slot(function, outer)?;
        let inner_start = start_slot(function, inner)?;
        let outer_guard = guard_slot(function, outer)?;
        let inner_guard = guard_slot(function, inner)?;
        let outer_update = update_slice(function, outer)?;
        let inner_update = update_slice(function, inner)?;

        let inner_preheader = function
            .blocks
            .get(inner.preheader())
            .ok_or(Reject::ControlBlocks)?;
        if inner.start_statement_index() != 0 || inner_preheader.statements.len() != 1 {
            return Err(Reject::StartShape);
        }
        for counted_loop in [outer, inner] {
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
        }
        let outer_latch = function
            .blocks
            .get(outer.latch())
            .ok_or(Reject::ControlBlocks)?;
        if outer_update.range.start != 0 || outer_update.range.end != outer_latch.statements.len() {
            return Err(Reject::OuterLatchShape);
        }
        let inner_latch = function
            .blocks
            .get(inner.latch())
            .ok_or(Reject::ControlBlocks)?;
        if inner_update.range.end != inner_latch.statements.len() {
            return Err(Reject::InnerLatchShape);
        }

        if !start_inputs_available(function, &outer_start)
            || !start_inputs_available(function, &inner_start)
            || !guard_inputs_available(function, &outer_guard, outer.iterator())
            || !guard_inputs_available(function, &inner_guard, inner.iterator())
        {
            return Err(Reject::ControlUnavailable);
        }

        Ok(Self {
            outer_start,
            inner_start,
            outer_guard,
            inner_guard,
            outer_update,
            inner_update,
        })
    }

    fn apply(self, function: &mut MirFunction) -> Result<(), CompileError> {
        self.validate(function)?;

        // Extract every fallible source view before mutating MIR. The actual
        // bundle swap is allocation-neutral in IR shape: it adds no blocks or
        // locals, while changing the hot byte stride selected by the proof.
        // PERF: retaining the existing CFG avoids code-size and register-
        // pressure growth while enabling later address recurrence lowering.
        let outer_guard_rvalue = assignment_rvalue(&self.outer_guard.original)?.clone();
        let inner_guard_rvalue = assignment_rvalue(&self.inner_guard.original)?.clone();

        replace_statement(
            function,
            &self.outer_start,
            self.inner_start.original.clone(),
        )?;
        replace_statement(
            function,
            &self.inner_start,
            self.outer_start.original.clone(),
        )?;

        replace_assignment_rvalue(function, &self.outer_guard, inner_guard_rvalue)?;
        replace_assignment_rvalue(function, &self.inner_guard, outer_guard_rvalue)?;

        replace_statement_slice(
            function,
            &self.outer_update,
            self.inner_update.original.clone(),
        )?;
        replace_statement_slice(function, &self.inner_update, self.outer_update.original)?;
        Ok(())
    }

    fn touched_blocks(&self) -> [BasicBlockId; 6] {
        [
            self.outer_start.block,
            self.inner_start.block,
            self.outer_guard.block,
            self.inner_guard.block,
            self.outer_update.block,
            self.inner_update.block,
        ]
    }

    fn validate(&self, function: &MirFunction) -> Result<(), CompileError> {
        for slot in [
            &self.outer_start,
            &self.inner_start,
            &self.outer_guard,
            &self.inner_guard,
        ] {
            let current = function
                .blocks
                .get(slot.block)
                .and_then(|block| block.statements.get(slot.index))
                .ok_or_else(|| invalidated_plan("statement slot disappeared"))?;
            if current != &slot.original {
                return Err(invalidated_plan("statement slot changed"));
            }
        }
        for slice in [&self.outer_update, &self.inner_update] {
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

fn start_inputs_available(function: &MirFunction, slot: &StatementSlot) -> bool {
    let Statement::Assign { rvalue, .. } = &slot.original else {
        return false;
    };
    rvalue_inputs_available(function, rvalue, None)
}

fn guard_inputs_available(function: &MirFunction, slot: &StatementSlot, iterator: LocalId) -> bool {
    let Statement::Assign { rvalue, .. } = &slot.original else {
        return false;
    };
    rvalue_inputs_available(function, rvalue, Some(iterator))
}

fn rvalue_inputs_available(
    function: &MirFunction,
    rvalue: &Rvalue,
    iterator: Option<LocalId>,
) -> bool {
    let mut available = true;
    visit_rvalue_locals(rvalue, &mut |local| {
        if Some(local) == iterator {
            return;
        }
        available &= function
            .locals
            .get(local)
            .is_some_and(|declaration| declaration.kind == LocalKind::Param);
    });
    available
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
    NotTwoLoops,
    IteratorLiveOut,
    NonRectangular,
    ControlPolarity,
    ControlBlocks,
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
    const fn from_locality(reason: InterchangeLocalityReject) -> Self {
        match reason {
            InterchangeLocalityReject::NotTwoDimensional => Self::NotTwoLoops,
            InterchangeLocalityReject::ScalarEffect => Self::LocalityScalarEffect,
            InterchangeLocalityReject::CoefficientOutOfRange => Self::LocalityCoefficient,
            InterchangeLocalityReject::AccessWorsens => Self::LocalityWorsens,
            InterchangeLocalityReject::NoMaterialImprovement => Self::LocalityNoMaterialImprovement,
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
            Self::NotTwoLoops => "rejected_not_two_loops",
            Self::IteratorLiveOut => "rejected_iterator_live_out",
            Self::NonRectangular => "rejected_non_rectangular",
            Self::ControlPolarity => "rejected_control_polarity",
            Self::ControlBlocks => "rejected_control_blocks",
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
