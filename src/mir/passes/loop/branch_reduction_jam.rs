use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::affine::{GroupedLaneAccesses, have_same_static_index_domain};
use crate::mir::analysis::alias::StaticObjectFacts;
use crate::mir::core::expr::{
    assigned_copy, local_is_plain_i32, operand_const_i32 as i32_constant,
};
use crate::mir::core::lane_schedule::{GroupedLaneBody, LanePlan};
use crate::mir::core::liveness::{
    LoopTransformBudget, LoopTransformBudgetRejection, peak_register_pressure,
};
use crate::mir::core::loop_facts::LoopRewriteBoundaryError;
use crate::mir::core::loop_shape::{
    CountedLoop, JammedLoopControl, LaneFactor, LoopConditionForm,
    analyze_square_counted_loop_nest, clone_zero_initializers, find_multiply_add_reduction,
    match_accumulator_output_latch,
};
use crate::mir::core::scalar_transfer::{
    ConditionalPredicate, ScalarRegionAnalysisError, ScalarRegionTransfer,
};
use crate::mir::core::visit::{LocalAccessCounts, statement_def_place};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, rejection_reasons};
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{MirFunction, MirProgram, Operand, Place, Statement, Terminator};

/// Groups adjacent lanes of a strict branch-controlled integer reduction.
pub struct LoopBranchReductionJam;

// PERF: Require at least four complete groups for a predicated schedule so its
// cloned decision graph is amortized without guessing a runtime distribution.
const MIN_BRANCH_JAM_GROUPS: i32 = 4;
// PERF: The predicated schedule clones the predicate into four lane blocks.
// Bound code growth independently of the predicate's algebraic spelling.
const MAX_BRANCH_JAM_PREDICATE_STATEMENTS: usize = 4;

impl MirPass for LoopBranchReductionJam {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-branch-reduction-jam",
            "STARLIGHT_DISABLE_LOOP_BRANCH_REDUCTION_JAM",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let objects = StaticObjectFacts::new(program);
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
        .run(program, ctx, {
            move |function, analyses, counters| {
                optimize_function(function, analyses, counters, &objects)
            }
        })
    }
}

rejection_reasons! {
    #[derive(Debug, Clone, Copy)]
    enum Reject {
        ControlShape => Capability, "rejected_control_shape",
        NestShape => Capability, "rejected_nest_shape",
        InitializerShape => Capability, "rejected_initializer_shape",
        PredicateShape => Capability, "rejected_predicate_shape",
        BodyShape => Capability, "rejected_body_shape",
        LatchShape => Capability, "rejected_latch_shape",
        ScalarShape => Capability, "rejected_scalar_shape",
        Domain => Capability, "rejected_domain",
        Dependence => Capability, "rejected_dependence",
        AddressTaken => Capability, "rejected_address_taken",
        Pressure => Profitability, "rejected_pressure",
        Growth => Profitability, "rejected_growth",
        NoDynamicBenefit => Profitability, "rejected_no_dynamic_benefit",
        ExpensiveOperation => Profitability, "rejected_expensive_operation",
        DependencyHeight => Profitability, "rejected_dependency_height",
        BudgetUnknown => Profitability, "rejected_budget_unknown",
    }
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
    objects: &StaticObjectFacts,
) -> Result<ChangeSet, CompileError> {
    let loops = analyses.loops();
    let nest = analyses.loop_nest();
    let local_counts = LocalAccessCounts::analyze(function);

    for (outer_id, inner_id) in nest.innermost_pairs() {
        let (Some(outer_loop), Some(inner_loop)) =
            (loops.loops.get(outer_id), loops.loops.get(inner_id))
        else {
            continue;
        };

        counters.inc("nests_seen");
        match match_candidate(
            function,
            analyses,
            &local_counts,
            objects,
            outer_loop,
            inner_loop,
        ) {
            Ok(schedule) => {
                let factor = schedule.factor;
                let budget = schedule.budget;
                schedule.apply(function)?;
                counters.inc("rewrites");
                record_factor(counters, factor);
                counters.record_loop_transform_budget(budget);
                // The loop/dominance snapshot describes the scalar CFG. Stop
                // after one rewrite so a later candidate cannot consume it.
                return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
            }
            Err(reject) => counters.inc(reject.counter_name()),
        }
    }

    Ok(ChangeSet::none())
}

fn match_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    local_counts: &LocalAccessCounts,
    objects: &StaticObjectFacts,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Result<LanePlan, Reject> {
    let mut last_reject = Reject::Domain;
    for factor in LaneFactor::DESCENDING {
        match match_candidate_for_factor(
            function,
            analyses,
            local_counts,
            objects,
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
fn match_candidate_for_factor(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    local_counts: &LocalAccessCounts,
    objects: &StaticObjectFacts,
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
    if nest.outer.condition_form == LoopConditionForm::NeZero
        || nest.inner.condition_form == LoopConditionForm::NeZero
    {
        return Err(Reject::ControlShape);
    }
    let (region, predicate) = ScalarRegionTransfer::analyze_with_memory_inputs(
        function,
        cfg,
        local_counts,
        nest.inner.body,
    )
    .map_err(|error| match error {
        ScalarRegionAnalysisError::Control => Reject::ControlShape,
        ScalarRegionAnalysisError::Predicate => Reject::PredicateShape,
        ScalarRegionAnalysisError::Update => Reject::BodyShape,
    })?;
    if !nest.has_exact_inner_region([region.entry, region.update]) {
        return Err(Reject::NestShape);
    }
    let outer_guard = nest.outer;
    let inner_guard = nest.inner;
    let inner_latch = inner_guard.latch;
    let outer_values = nest.outer_values;
    if region.join != inner_latch {
        return Err(Reject::ControlShape);
    }

    let outer_blocks = nest.outer_blocks;
    let defined = nest.outer_defs;

    if !matches!(
        region.predicate,
        ConditionalPredicate::Direct {
            update_on_true: true,
            ..
        }
    ) || predicate.statements.len() > MAX_BRANCH_JAM_PREDICATE_STATEMENTS
        || !predicate.local_inputs.is_empty()
    {
        return Err(Reject::PredicateShape);
    }
    let update = region.update;
    let [predicate_lhs, predicate_rhs] = predicate.memory_inputs.as_slice() else {
        return Err(Reject::PredicateShape);
    };
    if !matches!(predicate_lhs, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
        || !matches!(predicate_rhs, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
    {
        return Err(Reject::PredicateShape);
    }
    let reduction = find_multiply_add_reduction(
        function,
        &function
            .blocks
            .get(update)
            .ok_or(Reject::BodyShape)?
            .statements,
    )
    .ok_or(Reject::BodyShape)?;
    let accumulator = reduction.accumulator;
    let inner_initializers = clone_zero_initializers(
        function,
        local_counts,
        &inner_guard,
        &[inner_guard.induction, accumulator],
    )
    .ok_or(Reject::InitializerShape)?;
    let inner_update =
        match_inner_update(function, local_counts, &inner_guard).ok_or(Reject::BodyShape)?;
    let latch = match_accumulator_output_latch(function, &outer_guard, accumulator)
        .ok_or(Reject::LatchShape)?;
    let Place::Local(inner_update_temp) =
        statement_def_place(inner_update.first().ok_or(Reject::BodyShape)?)
            .ok_or(Reject::BodyShape)?
    else {
        return Err(Reject::BodyShape);
    };
    let mut lane_private = reduction.defined_locals.clone();
    lane_private.extend(predicate.defined_locals.iter().copied());
    lane_private.push(*inner_update_temp);
    let boundary = outer_values
        .scalar_remainder_contract(lane_private, outer_guard.exit)
        .map_err(|error| match error {
            LoopRewriteBoundaryError::AddressExposed(_) => Reject::AddressTaken,
            LoopRewriteBoundaryError::Output(_) => Reject::ScalarShape,
        })?;
    let Statement::Assign { place: output, .. } = &latch.output else {
        return Err(Reject::LatchShape);
    };
    let grouped = GroupedLaneAccesses::analyze(
        analyses.alias(),
        output,
        &[
            (predicate_lhs, predicate_rhs),
            (&reduction.lhs, &reduction.rhs),
        ],
        &defined,
        outer_guard.induction,
        &[outer_guard.induction, inner_guard.induction],
        factor.step(),
        ScalarType::I32,
        &[],
        &[],
    )
    .ok_or(Reject::Dependence)?;
    let [predicate_roles, reduction_roles] = grouped.roles.as_slice() else {
        return Err(Reject::Dependence);
    };
    if !have_same_static_index_domain(
        function,
        analyses.alias(),
        objects,
        &predicate_roles.invariant_access,
        &reduction_roles.invariant_access,
    ) {
        return Err(Reject::Dependence);
    }
    let lane_stride = predicate_roles
        .varying_access
        .offset()
        .coeff(inner_guard.induction)
        .min(
            reduction_roles
                .varying_access
                .offset()
                .coeff(inner_guard.induction),
        );
    if lane_stride <= 1 {
        return Err(Reject::Dependence);
    }

    let mut mandatory_distinct = vec![
        outer_guard.induction,
        inner_guard.induction,
        *inner_update_temp,
        latch.update_temp,
        outer_guard.comparison,
        inner_guard.comparison,
    ];
    mandatory_distinct.extend(reduction.defined_locals.iter().copied());
    mandatory_distinct.extend(predicate.defined_locals.iter().copied());
    let mut distinct = HashSet::new();
    if mandatory_distinct
        .iter()
        .any(|local| !distinct.insert(*local))
    {
        return Err(Reject::ScalarShape);
    }
    // A guard may branch directly on its comparison or copy that comparison
    // into one fresh bool local. Any other role reuse changes only one lane
    // after duplication, so reject it instead of trusting frontend temp hygiene.
    for (condition, comparison) in [
        (outer_guard.condition, outer_guard.comparison),
        (inner_guard.condition, inner_guard.comparison),
    ] {
        if condition != comparison && !distinct.insert(condition) {
            return Err(Reject::ScalarShape);
        }
    }
    if !distinct
        .iter()
        .all(|local| local_is_plain_i32(function, *local))
    {
        return Err(Reject::ScalarShape);
    }

    let Some(bound) = i32_constant(&outer_guard.bound).filter(|bound| {
        *bound >= factor.step() * MIN_BRANCH_JAM_GROUPS && lane_stride >= i64::from(factor.step())
    }) else {
        return Err(Reject::Domain);
    };
    let original_pressure = peak_register_pressure(function, cfg, &outer_blocks);
    // PERF: Wider schedules execute fewer grouped outer-loop branches but keep
    // more lane indices and accumulators live. Try 8/4/2 in that order and let
    // measured MIR pressure select the widest factor with backend headroom.
    let budget = LoopTransformBudget::grouped_conditional(factor, predicate.statements.len(), 2)
        .assess_lane(original_pressure)
        .map_err(budget_reject)?;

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
        body: GroupedLaneBody::Conditional {
            predicate: predicate.statements,
            condition: predicate.condition,
            lhs: reduction.lhs,
            rhs: reduction.rhs,
            base_limit: bound
                .checked_sub(factor.last_offset())
                .ok_or(Reject::Domain)?,
        },
        inner_update,
        output: latch.output,
        promotions: vec![
            predicate_roles.invariant.clone(),
            reduction_roles.invariant.clone(),
        ],
    })
}

fn match_inner_update(
    function: &MirFunction,
    local_counts: &LocalAccessCounts,
    counted: &CountedLoop,
) -> Option<Vec<Statement>> {
    let block = function.blocks.get(counted.latch)?;
    let update = counted.clone_induction_update(function)?;
    if counted.step != 1
        || update.is_empty()
        || !matches!(block.terminator, Terminator::Goto(_))
        || block
            .statements
            .iter()
            .enumerate()
            .any(|(index, statement)| {
                !counted.induction_update_statements.contains(&index)
                    && !assigned_copy(statement).is_some_and(|(destination, _)| {
                        local_counts.is_single_def_unused(destination)
                    })
            })
    {
        return None;
    }
    Some(update)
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
