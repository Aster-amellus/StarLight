use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::affine::{
    AffineConstraint, AffineExpr, AffineMemoryAccess, AffineResolver, GroupedLaneAccesses,
};
use crate::mir::core::expr::{const_i32, copied_local, local_is_plain_i32, local_is_plain_scalar};
use crate::mir::core::lane_schedule::{
    GroupedLaneBody, InnerReplayFactor, LanePlan, LaneReplayPlan, LaneReplayPredicate,
    ReductionProductSchedule, scale_unit_induction_update,
};
use crate::mir::core::liveness::{
    LoopTransformAssessment, LoopTransformBudget, LoopTransformBudgetRejection, RegisterPressure,
    peak_register_pressure,
};
use crate::mir::core::loop_facts::LoopValueContract;
use crate::mir::core::loop_shape::{
    CountedLoop, JammedLoopControl, LaneFactor, analyze_guarded_counted_loop_nest,
    analyze_perfect_counted_loop_nest, analyze_square_counted_loop_nest, clone_zero_initializers,
    find_multiply_add_reduction, match_accumulator_output_latch, unique_goto_preheader,
};
use crate::mir::core::scalar_transfer::{ScalarPredicateTransfer, ScalarReplayPolicy};
use crate::mir::core::visit::{
    LocalAccessCounts, statement_def_place, visit_place_operands_mut, visit_statement_operands_mut,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, rejection_reasons};
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlockId, LocalId, MirFunction, MirProgram, MirType, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub struct LoopUnrollAndJam;

// PERF: The staged guards and the jammed loop's three extra address cursors
// add one integer value per additional lane at their respective pressure peak;
// row indices die after the cursor seeds are formed. Reserve the same five
// integer registers as the reduction path.
// PERF: LICM may turn the lane-private factors plus the shared row value into
// loop-carried FPR values. Keep eight of RV64's 32 FPRs available for
// lowering and short-lived arithmetic results; final assembly remains the
// authoritative spill gate.
const MAX_GROUPED_MIR_FLOAT_LOCALS: usize = 24;
// PERF: The all-active integer template retains lane predicates outside the
// inner loop and is admitted only through factor 2/4 plus the final spill
// audit. RV64 has enough allocatable GPRs for the observed 25-value factor-two
// peak; the generic reduction cap of 20 would reject it before code generation.
const MAX_PREDICATED_POINTWISE_INTEGER_LOCALS: usize = 25;
impl MirPass for LoopUnrollAndJam {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-unroll-and-jam",
            "STARLIGHT_DISABLE_LOOP_UNROLL_AND_JAM",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                cfg: true,
                dom: true,
                loops: true,
                loop_nest: true,
                alias: true,
                scev: true,
                value_stability: true,
                ..AnalysisUsage::none()
            },
        )
        .run(program, ctx, optimize_function)
    }
}

rejection_reasons! {
    #[derive(Debug, Clone, Copy)]
    enum Reject {
        ControlShape => Capability, "rejected_control_shape",
        NestShape => Capability, "rejected_nest_shape",
        InitializerShape => Capability, "rejected_initializer_shape",
        BodyShape => Capability, "rejected_body_shape",
        LatchShape => Capability, "rejected_latch_shape",
        ScalarShape => Capability, "rejected_scalar_shape",
        Domain => Capability, "rejected_domain",
        Induction => Capability, "rejected_induction",
        Dependence => Capability, "rejected_dependence",
        Pressure => Profitability, "rejected_pressure",
        Growth => Profitability, "rejected_growth",
        NoDynamicBenefit => Profitability, "rejected_no_dynamic_benefit",
        ExpensiveOperation => Profitability, "rejected_expensive_operation",
        DependencyHeight => Profitability, "rejected_dependency_height",
        BudgetUnknown => Profitability, "rejected_budget_unknown",
    }
}

impl Reject {
    const fn is_shape(self) -> bool {
        matches!(
            self,
            Self::ControlShape
                | Self::NestShape
                | Self::InitializerShape
                | Self::BodyShape
                | Self::LatchShape
                | Self::ScalarShape
        )
    }
}

enum Candidate {
    Reduction(LanePlan),
    Pointwise(LaneReplayPlan),
}

impl Candidate {
    fn factor(&self) -> LaneFactor {
        match self {
            Self::Reduction(plan) => plan.factor,
            Self::Pointwise(plan) => plan.factor,
        }
    }

    fn budget(&self) -> LoopTransformAssessment {
        match self {
            Self::Reduction(plan) => plan.budget,
            Self::Pointwise(plan) => plan.budget,
        }
    }

    fn interleaves_latency_chains(&self) -> bool {
        match self {
            Self::Reduction(plan) => plan.interleaves_latency_chains(),
            Self::Pointwise(plan) => plan.interleaves_latency_chains(),
        }
    }

    fn is_predicated_pointwise(&self) -> bool {
        matches!(self, Self::Pointwise(plan) if plan.predicate.is_some())
    }

    fn inner_replay(&self) -> InnerReplayFactor {
        match self {
            Self::Reduction(_) => InnerReplayFactor::One,
            Self::Pointwise(plan) => plan.inner_replay,
        }
    }

    fn outer_preheader(&self) -> BasicBlockId {
        match self {
            Self::Reduction(plan) => plan.control.outer_preheader,
            Self::Pointwise(plan) => plan.control.outer_preheader,
        }
    }
}

#[derive(Clone, Copy)]
struct CandidateRejections {
    reduction: Reject,
    pointwise: Reject,
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let loops = analyses.loops();
    let nest = analyses.loop_nest();
    let local_counts = LocalAccessCounts::analyze(function);
    let mut planned = Vec::new();
    let mut claimed_blocks = HashSet::new();

    for (outer_id, inner_id) in nest.innermost_pairs() {
        let (Some(outer_loop), Some(inner_loop)) =
            (loops.loops.get(outer_id), loops.loops.get(inner_id))
        else {
            continue;
        };

        counters.inc("nests_seen");
        if outer_loop
            .blocks
            .iter()
            .any(|block| claimed_blocks.contains(block))
        {
            counters.inc("overlapping_candidates_skipped");
            continue;
        }
        match match_candidate(
            function,
            analyses,
            &local_counts,
            outer_id,
            inner_id,
            outer_loop,
            inner_loop,
        ) {
            Ok(candidate) => {
                let mut footprint = outer_loop.blocks.iter().copied().collect::<HashSet<_>>();
                footprint.insert(candidate.outer_preheader());
                claimed_blocks.extend(footprint.iter().copied());
                planned.push(candidate);
            }
            Err(rejections) => {
                for reject in [rejections.reduction, rejections.pointwise] {
                    counters.inc(reject.counter_name());
                    if reject.is_shape() {
                        counters.inc("rejected_shape");
                    }
                }
            }
        }
    }

    if planned.is_empty() {
        return Ok(ChangeSet::none());
    }
    // PERF: Every candidate was costed against the same unmodified function,
    // and disjoint footprints guarantee that appending one grouped CFG cannot
    // invalidate another candidate's original redirect boundary. Planning
    // first avoids rebuilding loop/SCEV/alias analyses once per hot nest.
    for candidate in planned {
        let pointwise = matches!(candidate, Candidate::Pointwise(_));
        let predicated_pointwise = candidate.is_predicated_pointwise();
        let inner_replay = candidate.inner_replay();
        let interleaved = candidate.interleaves_latency_chains();
        let factor = candidate.factor();
        let budget = candidate.budget();
        apply_candidate(function, candidate)?;
        counters.inc("rewrites");
        if pointwise {
            counters.inc("pointwise_rewrites");
        }
        if predicated_pointwise {
            counters.inc("predicated_pointwise_rewrites");
        }
        match inner_replay {
            InnerReplayFactor::One => {}
            InnerReplayFactor::Two => counters.inc("inner_pair_replays"),
            InnerReplayFactor::Four => counters.inc("inner_quad_replays"),
        }
        if interleaved {
            counters.inc("latency_interleaved_rewrites");
        }
        record_factor(counters, factor);
        counters.record_loop_transform_budget(budget);
    }
    Ok(ChangeSet::cfg().union(ChangeSet::locals()))
}

fn match_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    local_counts: &LocalAccessCounts,
    outer_id: usize,
    inner_id: usize,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Result<Candidate, CandidateRejections> {
    match match_reduction_candidate(function, analyses, local_counts, outer_loop, inner_loop) {
        Ok(candidate) => Ok(Candidate::Reduction(candidate)),
        Err(reduction) => match match_pointwise_candidate(
            function,
            analyses,
            local_counts,
            outer_id,
            inner_id,
            outer_loop,
            inner_loop,
        ) {
            Ok(candidate) => Ok(Candidate::Pointwise(candidate)),
            Err(pointwise) => Err(CandidateRejections {
                reduction,
                pointwise,
            }),
        },
    }
}

fn match_reduction_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    local_counts: &LocalAccessCounts,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Result<LanePlan, Reject> {
    let mut last_reject = Reject::Domain;
    for factor in LaneFactor::DESCENDING {
        match match_reduction_candidate_for_factor(
            function,
            analyses,
            local_counts,
            outer_loop,
            inner_loop,
            factor,
        ) {
            Ok(plan) => return Ok(plan),
            Err(
                reject @ (Reject::Domain
                | Reject::Dependence
                | Reject::Pressure
                | Reject::Growth
                | Reject::NoDynamicBenefit
                | Reject::ExpensiveOperation
                | Reject::DependencyHeight
                | Reject::BudgetUnknown),
            ) => {
                last_reject = reject;
            }
            Err(reject) => return Err(reject),
        }
    }
    Err(last_reject)
}

fn match_reduction_candidate_for_factor(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    local_counts: &LocalAccessCounts,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
    factor: LaneFactor,
) -> Result<LanePlan, Reject> {
    let cfg = analyses.cfg();
    let nest =
        analyze_square_counted_loop_nest(function, cfg, analyses.scev(), outer_loop, inner_loop)
            .ok_or(Reject::ControlShape)?;
    let Some(stability) = analyses.try_value_stability() else {
        return Err(Reject::ControlShape);
    };
    if !stability.all_operands_are_loop_invariant(
        function,
        [
            (outer_loop, &nest.outer.bound),
            (inner_loop, &nest.inner.bound),
        ],
    ) {
        return Err(Reject::ControlShape);
    }
    if !nest.has_exact_inner_region([]) {
        return Err(Reject::NestShape);
    }
    let outer_guard = nest.outer;
    let inner_guard = nest.inner;
    let outer_values = nest.outer_values;
    let outer_blocks = nest.outer_blocks;
    let defined = nest.outer_defs;

    let body = match_inner_body(function, &inner_guard).ok_or(Reject::BodyShape)?;
    let accumulator = body.accumulator;
    let inner_initializers = clone_zero_initializers(
        function,
        local_counts,
        &inner_guard,
        &[inner_guard.induction, accumulator],
    )
    .ok_or(Reject::InitializerShape)?;
    let latch = match_accumulator_output_latch(function, &outer_guard, accumulator)
        .ok_or(Reject::LatchShape)?;
    let boundary = outer_values
        .scalar_remainder_contract(body.defined_locals.iter().copied(), outer_guard.exit)
        .map_err(|_| Reject::ScalarShape)?;
    let Statement::Assign { place: output, .. } = &latch.output else {
        return Err(Reject::LatchShape);
    };
    let grouped = GroupedLaneAccesses::analyze(
        analyses.alias(),
        output,
        &[(&body.lhs, &body.rhs)],
        &defined,
        outer_guard.induction,
        &[outer_guard.induction, inner_guard.induction],
        factor.step(),
        ScalarType::I32,
        &[],
        &[],
    )
    .ok_or(Reject::Dependence)?;
    let [matrix] = grouped.roles.as_slice() else {
        return Err(Reject::Dependence);
    };
    let mut distinct = HashSet::from([
        outer_guard.induction,
        inner_guard.induction,
        body.inner_update_temp,
        latch.update_temp,
        outer_guard.condition,
        inner_guard.condition,
    ]);
    if body
        .defined_locals
        .iter()
        .any(|local| !distinct.insert(*local))
        || !distinct
            .iter()
            .all(|local| local_is_plain_i32(function, *local))
    {
        return Err(Reject::ScalarShape);
    }

    let original_pressure = peak_register_pressure(function, cfg, &outer_blocks);
    // PERF: Prefer lane-private products because they expose multiply latency
    // across independent reduction lanes. If only those extra product live
    // ranges exceed the pressure limit, retain the same factor with the proven
    // sequential schedule; narrower factors remain the outer fallback.
    let (budget, product_schedule) =
        match LoopTransformBudget::grouped_reduction_interleaved(factor, 1)
            .assess_lane(original_pressure)
        {
            Ok(budget) => (budget, ReductionProductSchedule::Interleaved),
            Err(LoopTransformBudgetRejection::Pressure) => (
                LoopTransformBudget::grouped_reduction(factor, 1)
                    .assess_lane(original_pressure)
                    .map_err(budget_reject)?,
                ReductionProductSchedule::Sequential,
            ),
            Err(reject) => return Err(budget_reject(reject)),
        };

    Ok(LanePlan {
        factor,
        budget,
        control: JammedLoopControl::from_counted_nest(
            function,
            &outer_guard,
            &inner_guard,
            inner_initializers,
            latch.update_temp,
            boundary,
        )
        .ok_or(Reject::ControlShape)?,
        carried: accumulator,
        body: GroupedLaneBody::Reduction {
            lhs: body.lhs,
            rhs: body.rhs,
            product_schedule,
        },
        inner_update: body.inner_update,
        output: latch.output,
        promotions: vec![matrix.invariant.clone()],
    })
}

#[derive(Clone)]
struct PointwiseBody {
    address: LocalId,
    output: Place,
    direct_inputs: [Operand; 2],
    private_locals: Vec<LocalId>,
    lane_body: Vec<Statement>,
    inner_update_temp: LocalId,
    inner_update: Vec<Statement>,
    value_type: ScalarType,
}

struct PointwisePredicate {
    transfer: ScalarPredicateTransfer,
    active_on_true: bool,
}

struct PointwiseControl {
    outer: CountedLoop,
    inner: CountedLoop,
    outer_values: LoopValueContract,
    outer_blocks: HashSet<BasicBlockId>,
    defined: HashSet<LocalId>,
    parent_induction: LocalId,
    domain: Vec<AffineConstraint>,
    predicate: Option<PointwisePredicate>,
}

#[allow(clippy::too_many_arguments)]
fn match_pointwise_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    local_counts: &LocalAccessCounts,
    outer_id: usize,
    inner_id: usize,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Result<LaneReplayPlan, Reject> {
    let mut last_reject = Reject::Domain;
    // PERF: Eight strict-FP pointwise lanes create eight simultaneous address
    // streams before loop reduction. On the frozen pressure sample that
    // defeated cursor formation and added frame traffic after GreedyRA. Start
    // at four lanes so the generic cursor pass can carry every stream; factor
    // two remains the pressure fallback.
    for factor in LaneFactor::DESCENDING.into_iter().skip(1) {
        match match_pointwise_candidate_for_factor(
            function,
            analyses,
            local_counts,
            outer_id,
            inner_id,
            outer_loop,
            inner_loop,
            factor,
        ) {
            Ok(plan) => return Ok(plan),
            Err(
                reject @ (Reject::Domain
                | Reject::Dependence
                | Reject::Pressure
                | Reject::Growth
                | Reject::NoDynamicBenefit
                | Reject::ExpensiveOperation
                | Reject::DependencyHeight
                | Reject::BudgetUnknown),
            ) => {
                last_reject = reject;
            }
            Err(reject) => return Err(reject),
        }
    }
    Err(last_reject)
}

#[allow(clippy::too_many_arguments)]
fn match_pointwise_candidate_for_factor(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    local_counts: &LocalAccessCounts,
    outer_id: usize,
    inner_id: usize,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
    factor: LaneFactor,
) -> Result<LaneReplayPlan, Reject> {
    let cfg = analyses.cfg();
    let control = match_pointwise_control(
        function,
        analyses,
        local_counts,
        outer_id,
        inner_id,
        outer_loop,
        inner_loop,
    )?;
    let PointwiseControl {
        outer: outer_guard,
        inner: inner_guard,
        outer_values,
        outer_blocks,
        defined,
        parent_induction,
        domain,
        predicate,
    } = control;

    let inner_initializers = clone_zero_initializers(
        function,
        local_counts,
        &inner_guard,
        &[inner_guard.induction],
    )
    .ok_or(Reject::InitializerShape)?;
    let body = match_pointwise_body(function, &inner_guard).ok_or(Reject::BodyShape)?;
    let outer_update_temp = outer_guard
        .exclusive_induction_update_temp(function)
        .ok_or(Reject::LatchShape)?;

    let mut boundary_locals = body.private_locals.clone();
    if let Some(predicate) = &predicate {
        boundary_locals.extend(predicate.transfer.defined_locals.iter().copied());
    }
    let boundary = outer_values
        .scalar_remainder_contract(boundary_locals, outer_guard.exit)
        .map_err(|_| Reject::ScalarShape)?;

    let pointwise = analyze_grouped_update_accesses(
        analyses.alias(),
        &defined,
        outer_guard.induction,
        inner_guard.induction,
        &body.direct_inputs,
        &body.output,
        factor,
        body.value_type,
        &domain,
    )?;
    if let Some(predicate) = &predicate {
        if body.value_type != ScalarType::I32
            || !matches!(
                predicate.transfer.memory_inputs.as_slice(),
                [input] if input == &pointwise.lane
            )
        {
            return Err(Reject::Dependence);
        }
    }

    let mut distinct = HashSet::from([
        parent_induction,
        outer_guard.induction,
        inner_guard.induction,
        outer_guard.condition,
        inner_guard.condition,
    ]);
    if distinct.len() != 5
        || predicate
            .as_ref()
            .is_some_and(|predicate| !distinct.insert(predicate.transfer.condition))
        || [
            (body.inner_update_temp, inner_guard.induction),
            (outer_update_temp, outer_guard.induction),
        ]
        .into_iter()
        .any(|(temporary, induction)| temporary != induction && !distinct.insert(temporary))
        || !distinct
            .iter()
            .all(|local| local_is_plain_i32(function, *local))
        || body
            .private_locals
            .iter()
            .any(|local| distinct.contains(local))
        || !function.locals.get(body.address).is_some_and(|decl| {
            matches!(decl.ty, MirType::Pointer { pointee } if pointee == body.value_type)
                && decl.object.is_none()
        })
    {
        return Err(Reject::ScalarShape);
    }

    let original_pressure = peak_register_pressure(function, cfg, &outer_blocks);
    let mut private_pressure = RegisterPressure::default();
    for local in &body.private_locals {
        match function
            .locals
            .get(*local)
            .map(|declaration| declaration.ty)
        {
            Some(MirType::I32 | MirType::CInteger(_) | MirType::Pointer { .. }) => {
                private_pressure.integer += 1
            }
            Some(MirType::F32 | MirType::F64) => private_pressure.float += 1,
            Some(MirType::Vector(_) | MirType::Mask(_)) => return Err(Reject::ScalarShape),
            Some(MirType::Void) | None => return Err(Reject::ScalarShape),
        }
    }
    let budget_model = if let Some(predicate) = &predicate {
        LoopTransformBudget::grouped_predicated_pointwise(
            factor,
            body.value_type,
            MAX_PREDICATED_POINTWISE_INTEGER_LOCALS,
            MAX_GROUPED_MIR_FLOAT_LOCALS,
            body.lane_body.len(),
            predicate.transfer.statements.len(),
            private_pressure,
        )
    } else {
        if body.value_type != ScalarType::F32 {
            return Err(Reject::BodyShape);
        }
        LoopTransformBudget::grouped_pointwise(
            factor,
            MAX_GROUPED_MIR_FLOAT_LOCALS,
            body.lane_body.len(),
            private_pressure,
        )
    };
    let scalar_budget = budget_model
        .assess_lane(original_pressure)
        .map_err(budget_reject)?;
    let grouped_iteration_statements = factor
        .width()
        .saturating_mul(body.lane_body.len().saturating_sub(1))
        .saturating_add(1);
    let mut selected_replay = None;
    // PERF: Four inner iterations halve the remaining pair-loop backedges and
    // cursor updates without widening any outer lane state. Try it before the
    // existing pair schedule; either growth or an unrepresentable affine
    // offset falls back to factor two, then to the scalar grouped loop.
    for replay in [InnerReplayFactor::Four, InnerReplayFactor::Two] {
        let iterations = replay.iterations();
        if pointwise.output_stride.checked_mul(iterations).is_none()
            || scale_unit_induction_update(
                &body.inner_update,
                body.inner_update_temp,
                inner_guard.induction,
                iterations,
            )
            .is_none()
        {
            continue;
        }
        // The replay body and scalar tail together clone `iterations` more
        // grouped iterations than the scalar schedule, plus three control
        // statements used to form and test the replay limit.
        let additional_statements = grouped_iteration_statements
            .saturating_mul(iterations as usize)
            .saturating_add(3);
        match budget_model
            .with_inner_replay(additional_statements)
            .assess_lane(original_pressure)
        {
            Ok(budget) => {
                selected_replay = Some((budget, replay));
                break;
            }
            Err(LoopTransformBudgetRejection::Growth) => {}
            Err(rejection) => return Err(budget_reject(rejection)),
        }
    }
    let (budget, inner_replay) = selected_replay.unwrap_or((scalar_budget, InnerReplayFactor::One));

    let predicate = predicate.map(|predicate| LaneReplayPredicate {
        statements: predicate.transfer.statements,
        condition: predicate.transfer.condition,
        active_on_true: predicate.active_on_true,
    });

    Ok(LaneReplayPlan {
        factor,
        budget,
        control: JammedLoopControl::from_counted_nest(
            function,
            &outer_guard,
            &inner_guard,
            inner_initializers,
            outer_update_temp,
            boundary,
        )
        .ok_or(Reject::ControlShape)?,
        common_seed: pointwise.common_seed,
        common_operand: pointwise.common,
        lane_operand: pointwise.lane,
        output_seed: pointwise.output_seed,
        output_address: body.address,
        output_stride: pointwise.output_stride,
        private_locals: body.private_locals,
        body: body.lane_body,
        inner_update: body.inner_update,
        inner_replay,
        value_type: body.value_type,
        predicate,
    })
}

#[allow(clippy::too_many_arguments)]
fn match_pointwise_control(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    local_counts: &LocalAccessCounts,
    outer_id: usize,
    inner_id: usize,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Result<PointwiseControl, Reject> {
    let cfg = analyses.cfg();
    let nest = analyses.loop_nest();
    if nest.parent(inner_id) != Some(outer_id) {
        return Err(Reject::NestShape);
    }
    let parent_id = nest.parent(outer_id).ok_or(Reject::Domain)?;
    let parent_loop = analyses
        .loops()
        .loops
        .get(parent_id)
        .ok_or(Reject::NestShape)?;
    let parent_preheader =
        unique_goto_preheader(function, cfg, parent_loop).ok_or(Reject::ControlShape)?;
    let parent_guard = analyses
        .exact_forward_lt_loop(function, parent_loop)
        .ok_or(Reject::ControlShape)?;

    if let Some(counted) =
        analyze_perfect_counted_loop_nest(function, cfg, analyses.scev(), outer_loop, inner_loop)
    {
        if !counted.has_exact_inner_region([]) {
            return Err(Reject::NestShape);
        }
        let Some(stability) = analyses.try_value_stability() else {
            return Err(Reject::ControlShape);
        };
        if !stability.all_operands_are_loop_invariant(
            function,
            [
                (outer_loop, &counted.outer.bound),
                (inner_loop, &counted.inner.bound),
            ],
        ) {
            return Err(Reject::ControlShape);
        }
        let outer = counted.outer;
        let inner = counted.inner;
        if outer.bound != inner.bound || outer.bound != parent_guard.bound {
            return Err(Reject::Domain);
        }
        let source_row =
            successor_start_source(function, analyses, outer.preheader, outer.induction)
                .ok_or(Reject::InitializerShape)?;
        if parent_guard.induction != source_row || counted.outer_defs.contains(&source_row) {
            return Err(Reject::Domain);
        }
        if !parent_guard.has_zero_start_unit_step_from(parent_preheader)
            || outer.step != 1
            || !inner.has_zero_start_unit_step_from(inner.preheader)
        {
            return Err(Reject::Induction);
        }
        let outer_induction = outer.induction;
        return Ok(PointwiseControl {
            outer,
            inner,
            outer_values: counted.outer_values,
            outer_blocks: counted.outer_blocks,
            defined: counted.outer_defs,
            parent_induction: source_row,
            domain: vec![AffineConstraint::GreaterEqual(
                AffineExpr::term(outer_induction, 1)
                    .sub(AffineExpr::term(source_row, 1))
                    .sub(AffineExpr::constant(1)),
            )],
            predicate: None,
        });
    }

    let counted =
        analyze_guarded_counted_loop_nest(function, cfg, analyses.scev(), outer_loop, inner_loop)
            .ok_or(Reject::ControlShape)?;
    let Some(stability) = analyses.try_value_stability() else {
        return Err(Reject::ControlShape);
    };
    if !stability.all_operands_are_loop_invariant(
        function,
        [
            (outer_loop, &counted.outer.bound),
            (inner_loop, &counted.inner.bound),
        ],
    ) {
        return Err(Reject::ControlShape);
    }
    let outer = counted.outer;
    let inner = counted.inner;
    if outer.bound != inner.bound
        || outer.bound != parent_guard.bound
        || counted.outer_defs.contains(&parent_guard.induction)
    {
        return Err(Reject::Domain);
    }
    if !parent_guard.has_zero_start_unit_step_from(parent_preheader)
        || !outer.has_zero_start_unit_step_from(outer.preheader)
        || !inner.has_zero_start_unit_step_from(inner.preheader)
    {
        return Err(Reject::Induction);
    }
    let predicate_block = function
        .blocks
        .get(counted.predicate)
        .ok_or(Reject::ControlShape)?;
    let Terminator::SwitchBool { discr, .. } = &predicate_block.terminator else {
        return Err(Reject::ControlShape);
    };
    let transfer = ScalarPredicateTransfer::analyze(function, predicate_block, discr, true)
        .ok_or(Reject::BodyShape)?;
    if transfer.statements.is_empty()
        || transfer
            .defined_locals
            .iter()
            .any(|local| !local_counts.is_single_def_single_use(*local))
        || transfer
            .local_inputs
            .iter()
            .any(|local| *local != outer.induction && counted.outer_defs.contains(local))
    {
        return Err(Reject::ScalarShape);
    }
    Ok(PointwiseControl {
        outer,
        inner,
        outer_values: counted.outer_values,
        outer_blocks: counted.outer_blocks,
        defined: counted.outer_defs,
        parent_induction: parent_guard.induction,
        domain: Vec::new(),
        predicate: Some(PointwisePredicate {
            transfer,
            active_on_true: counted.inner_on_true,
        }),
    })
}

fn match_pointwise_body(function: &MirFunction, counted: &CountedLoop) -> Option<PointwiseBody> {
    let block = function.blocks.get(counted.latch)?;
    let writeback_index = counted.induction_writeback_index(function)?;
    if counted.step != 1
        || !matches!(block.terminator, Terminator::Goto(_))
        || block.statements.iter().enumerate().any(|(index, _)| {
            index >= writeback_index && !counted.induction_update_statements.contains(&index)
        })
    {
        return None;
    }
    let lane_body = block
        .statements
        .iter()
        .enumerate()
        .filter(|(index, _)| !counted.induction_update_statements.contains(index))
        .map(|(_, statement)| statement.clone())
        .collect::<Vec<_>>();

    let mut address = None;
    let mut output = None;
    let mut store_count = 0;
    let mut value_type = None;
    let mut private_locals = Vec::new();
    for statement in &lane_body {
        match statement {
            Statement::Assign {
                place: Place::Local(destination),
                rvalue: Rvalue::AddressOf(place),
            } if address.is_none() => {
                address = Some(*destination);
                output = Some(place.clone());
                private_locals.push(*destination);
            }
            Statement::Assign {
                place: Place::Local(destination),
                ..
            } => private_locals.push(*destination),
            Statement::Store { ty, .. } => {
                if value_type.is_some_and(|value_type| value_type != *ty) {
                    return None;
                }
                value_type = Some(*ty);
                store_count += 1;
            }
            Statement::Assign { .. }
            | Statement::StorePointer { .. }
            | Statement::ZeroInit { .. } => {
                return None;
            }
        }
    }
    let address = address?;
    let output = output?;
    let value_type = value_type?;
    if store_count != 1
        || lane_body
            .iter()
            .filter(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(destination),
                        rvalue: Rvalue::AddressOf(_),
                    } if *destination == address
                )
            })
            .count()
            != 1
        || !lane_body.iter().all(|statement| {
            pointwise_statement_is_replayable(function, statement, address, value_type)
        })
    {
        return None;
    }
    private_locals.sort_by_key(|local| local.raw());
    private_locals.dedup();

    let mut direct_inputs = Vec::new();
    for statement in &lane_body {
        let mut statement = statement.clone();
        visit_statement_operands_mut(&mut statement, &mut |operand| {
            if matches!(operand, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
                && !direct_inputs.contains(operand)
            {
                direct_inputs.push(operand.clone());
            }
        });
    }
    let [first, second] = direct_inputs.as_slice() else {
        return None;
    };

    Some(PointwiseBody {
        address,
        output,
        direct_inputs: [first.clone(), second.clone()],
        private_locals,
        lane_body,
        inner_update_temp: counted.induction_update_temp(function)?,
        inner_update: counted.clone_induction_update(function)?,
        value_type,
    })
}

fn pointwise_statement_is_replayable(
    function: &MirFunction,
    statement: &Statement,
    address: LocalId,
    value_type: ScalarType,
) -> bool {
    match statement {
        Statement::Assign {
            place: Place::Local(destination),
            rvalue: rvalue @ Rvalue::AddressOf(_),
        } => {
            *destination == address
                && ScalarReplayPolicy::IndexedOrLocal { address }.accepts_rvalue(rvalue)
        }
        Statement::Assign {
            place: Place::Local(destination),
            rvalue,
        } => {
            local_is_plain_scalar(function, *destination, value_type)
                && !matches!(rvalue, Rvalue::Binary { ty, .. } if *ty != value_type)
                && !matches!(rvalue, Rvalue::Cast { to, .. } if *to != value_type)
                && ScalarReplayPolicy::IndexedOrLocal { address }.accepts_rvalue(rvalue)
        }
        Statement::Store {
            address: store_address,
            value,
            ty,
        } => {
            *ty == value_type
                && copied_local(store_address) == Some(address)
                && matches!(value, Operand::Copy(place) if matches!(place.as_ref(), Place::Local(_)))
        }
        Statement::Assign { .. } | Statement::StorePointer { .. } | Statement::ZeroInit { .. } => {
            false
        }
    }
}

fn successor_start_source(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    preheader: BasicBlockId,
    induction: LocalId,
) -> Option<LocalId> {
    let statements = &function.blocks.get(preheader)?.statements;
    let assigned = statements
        .iter()
        .filter_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(local),
                ..
            }
            | Statement::ZeroInit {
                place: Place::Local(local),
                ..
            }
            | Statement::StorePointer {
                place: Place::Local(local),
                ..
            } => Some(*local),
            Statement::Assign { .. }
            | Statement::ZeroInit { .. }
            | Statement::Store { .. }
            | Statement::StorePointer { .. } => None,
        })
        .collect::<HashSet<_>>();
    let variables = function
        .locals
        .iter()
        .map(|(local, _)| local)
        .filter(|local| !assigned.contains(local))
        .collect::<Vec<_>>();
    let expression = AffineResolver::at_block_end(function, analyses.dom(), preheader)?
        .resolve(induction, &variables)?;
    let (source, offset) = expression.unit_local_with_offset()?;
    (offset == 1 && source != induction).then_some(source)
}

#[derive(Clone)]
struct InnerBody {
    accumulator: LocalId,
    lhs: Operand,
    rhs: Operand,
    defined_locals: Vec<LocalId>,
    inner_update_temp: LocalId,
    inner_update: Vec<Statement>,
}

fn match_inner_body(function: &MirFunction, counted: &CountedLoop) -> Option<InnerBody> {
    let block = function.blocks.get(counted.latch)?;
    let lane_body = block
        .statements
        .iter()
        .enumerate()
        .filter(|(index, _)| !counted.induction_update_statements.contains(index))
        .map(|(_, statement)| statement.clone())
        .collect::<Vec<_>>();
    let reduction = find_multiply_add_reduction(function, &lane_body)?;
    if counted.step != 1
        || counted.induction_update_statements.is_empty()
        || !matches!(block.terminator, Terminator::Goto(_))
    {
        return None;
    }
    if !matches!(&reduction.lhs, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
        || !matches!(&reduction.rhs, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
    {
        return None;
    }
    let inner_update = counted.clone_induction_update(function)?;
    let Place::Local(inner_update_temp) = statement_def_place(inner_update.first()?)? else {
        return None;
    };

    Some(InnerBody {
        accumulator: reduction.accumulator,
        lhs: reduction.lhs,
        rhs: reduction.rhs,
        defined_locals: reduction.defined_locals,
        inner_update_temp: *inner_update_temp,
        inner_update,
    })
}

#[derive(Clone)]
struct PointwisePattern {
    common_seed: Place,
    common: Operand,
    lane: Operand,
    output_seed: Place,
    output_stride: i32,
}

#[allow(clippy::too_many_arguments)]
fn analyze_grouped_update_accesses(
    alias: &crate::mir::analysis::alias::AliasFacts,
    region_defs: &HashSet<LocalId>,
    outer_induction: LocalId,
    inner_induction: LocalId,
    inputs: &[Operand; 2],
    output: &Place,
    factor: LaneFactor,
    value_type: ScalarType,
    domain: &[AffineConstraint],
) -> Result<PointwisePattern, Reject> {
    let [lhs, rhs] = inputs;
    let grouped = GroupedLaneAccesses::analyze(
        alias,
        output,
        &[(lhs, rhs)],
        region_defs,
        outer_induction,
        &[outer_induction, inner_induction],
        factor.step(),
        value_type,
        domain,
        &[],
    )
    .ok_or(Reject::Dependence)?;
    let [role] = grouped.roles.as_slice() else {
        return Err(Reject::Dependence);
    };
    if role.invariant_access.offset().coeff(inner_induction) != 1
        || role.varying_access.offset().coeff(inner_induction) != 0
    {
        return Err(Reject::Dependence);
    }
    let Operand::Copy(common_place) = &role.invariant else {
        return Err(Reject::BodyShape);
    };
    let common_seed = address_seed_at_zero(common_place, inner_induction);
    let output_access = AffineMemoryAccess::from_place(output).ok_or(Reject::Dependence)?;
    let output_stride = i32::try_from(output_access.offset().coeff(inner_induction))
        .map_err(|_| Reject::Dependence)?;
    if !access_root_is_region_invariant(&output_access, region_defs) {
        return Err(Reject::Dependence);
    }

    Ok(PointwisePattern {
        common_seed,
        common: role.invariant.clone(),
        lane: role.varying.clone(),
        output_seed: address_seed_at_zero(output, inner_induction),
        output_stride,
    })
}

fn address_seed_at_zero(place: &Place, induction: LocalId) -> Place {
    let mut seed = place.clone();
    visit_place_operands_mut(&mut seed, &mut |operand| {
        if copied_local(operand) == Some(induction) {
            *operand = const_i32(0);
        }
    });
    seed
}

fn access_root_is_region_invariant(
    access: &AffineMemoryAccess,
    region_defs: &HashSet<LocalId>,
) -> bool {
    match access.root() {
        Place::Local(local) | Place::Deref(local) => !region_defs.contains(local),
        Place::Global(_) => true,
        Place::Index { .. } | Place::PointerIndex { .. } => false,
    }
}

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
    match candidate {
        Candidate::Reduction(schedule) => schedule.apply(function),
        Candidate::Pointwise(schedule) => schedule.apply(function),
    }
}

fn record_factor(counters: &mut PassCounters, factor: LaneFactor) {
    match factor.width() {
        2 => counters.inc("factor_two_rewrites"),
        4 => counters.inc("factor_four_rewrites"),
        8 => counters.inc("factor_eight_rewrites"),
        _ => {}
    }
}

fn budget_reject(reject: LoopTransformBudgetRejection) -> Reject {
    match reject {
        LoopTransformBudgetRejection::Unknown => Reject::BudgetUnknown,
        LoopTransformBudgetRejection::Pressure => Reject::Pressure,
        LoopTransformBudgetRejection::Growth => Reject::Growth,
        LoopTransformBudgetRejection::NoDynamicBenefit => Reject::NoDynamicBenefit,
        LoopTransformBudgetRejection::ExpensiveOperation => Reject::ExpensiveOperation,
        LoopTransformBudgetRejection::DependencyHeight => Reject::DependencyHeight,
    }
}
