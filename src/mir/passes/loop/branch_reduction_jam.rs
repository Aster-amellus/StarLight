use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::affine::{GroupedRowLaneAccesses, have_same_static_index_domain};
use crate::mir::analysis::alias::{AliasFacts, StaticObjectFacts};
use crate::mir::core::conditional_region::{ConditionalPredicate, ScalarConditionalRegion};
use crate::mir::core::expr::{
    assigned_copy, copied_local, local_is_plain_i32, operand_const_i32 as i32_constant,
};
use crate::mir::core::lane_schedule::{GroupedLaneBody, GroupedLaneSchedule};
use crate::mir::core::liveness::{loop_integer_pressure_fits, peak_integer_pressure};
use crate::mir::core::loop_facts::LoopRewriteBoundaryError;
use crate::mir::core::loop_shape::{
    CountedLoop, GROUPED_LANE_STEP, JammedLoopControl, LoopConditionForm, MultiplyAddReduction,
    analyze_square_counted_loop_nest, clone_zero_initializers, find_multiply_add_reduction,
    match_accumulator_output_latch,
};
use crate::mir::core::scalar_transfer::{ScalarBlockTransfer, ScalarValue};
use crate::mir::core::visit::{LocalAccessCounts, statement_def_place};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, rejection_reasons};
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, Operand, Place, Statement,
    Terminator,
};

/// Groups four adjacent lanes of a strict branch-controlled integer reduction.
pub struct LoopBranchReductionJam;

// PERF: GreedyRA exposes 25 allocatable integer registers. Keep five registers
// for address lowering and other backend temporaries. The predicated schedule
// reuses one predicate scratch tuple, while four adjacent address streams keep
// three more lane indices and accumulators live.
const MAX_NEW_BRANCH_JAM_QUAD_INTEGER_LIVE: usize = 10;

// PERF: The four-lane schedule keeps the original scalar loop as a bounded
// tail. Require a direct, sufficiently large common trip count so its fixed
// decision-graph cost is amortized without guessing a runtime parameter range.
const MIN_BRANCH_JAM_QUAD_TRIP_COUNT: i32 = 16;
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
    }
}

#[derive(Clone)]
struct Predicate {
    statements: Vec<Statement>,
    locals: Vec<LocalId>,
    inputs: (Operand, Operand),
    condition: LocalId,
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
                schedule.apply(function)?;
                counters.inc("rewrites");
                counters.inc("factor_four_rewrites");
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
) -> Result<GroupedLaneSchedule, Reject> {
    let cfg = analyses.cfg();
    let nest =
        analyze_square_counted_loop_nest(function, cfg, analyses.scev(), outer_loop, inner_loop)
            .ok_or(Reject::ControlShape)?;
    let outer_guard = nest.outer;
    let inner_guard = nest.inner;
    if outer_guard.condition_form == LoopConditionForm::NeZero
        || inner_guard.condition_form == LoopConditionForm::NeZero
    {
        return Err(Reject::ControlShape);
    }
    let inner_preheader = inner_guard.preheader;
    let outer_latch = outer_guard.latch;
    let inner_latch = inner_guard.latch;
    let outer_values = nest.outer_values;

    let diamond = ScalarConditionalRegion::analyze(function, cfg, inner_guard.body)
        .ok_or(Reject::ControlShape)?;
    let ConditionalPredicate::Direct {
        condition,
        update_on_true: true,
    } = &diamond.predicate
    else {
        return Err(Reject::ControlShape);
    };
    if diamond.join != inner_latch {
        return Err(Reject::ControlShape);
    }
    let condition = copied_local(condition).ok_or(Reject::PredicateShape)?;

    let outer_blocks = nest.outer_blocks;
    let inner_blocks = nest.inner_blocks;
    let defined = nest.outer_defs;
    let expected_outer = HashSet::from([
        outer_loop.header,
        inner_preheader,
        inner_loop.header,
        diamond.entry,
        diamond.update,
        inner_latch,
        outer_latch,
    ]);
    let expected_inner = HashSet::from([
        inner_loop.header,
        diamond.entry,
        diamond.update,
        inner_latch,
    ]);
    if outer_blocks != expected_outer || inner_blocks != expected_inner {
        return Err(Reject::NestShape);
    }

    let predicate = match_predicate(function, diamond.entry, condition)?;
    let reduction = match_reduction(function, analyses.alias(), local_counts, diamond.update)
        .ok_or(Reject::BodyShape)?;
    let accumulator = reduction.accumulator;
    let inner_initializers = clone_zero_initializers(
        function,
        local_counts,
        &inner_guard,
        &[inner_guard.induction, accumulator],
    )
    .ok_or(Reject::InitializerShape)?;
    let inner_update = match_inner_update(function, analyses.alias(), local_counts, &inner_guard)
        .ok_or(Reject::BodyShape)?;
    let latch = match_accumulator_output_latch(function, &outer_guard, accumulator)
        .ok_or(Reject::LatchShape)?;
    let Place::Local(inner_update_temp) =
        statement_def_place(inner_update.first().ok_or(Reject::BodyShape)?)
            .ok_or(Reject::BodyShape)?
    else {
        return Err(Reject::BodyShape);
    };
    let mut lane_private = vec![accumulator];
    lane_private.extend(predicate.locals.iter().copied());
    lane_private.extend([
        reduction.product,
        reduction.accumulate_temp,
        *inner_update_temp,
    ]);
    let boundary = outer_values
        .scalar_remainder_contract(lane_private, outer_guard.exit)
        .map_err(|error| match error {
            LoopRewriteBoundaryError::AddressExposed(_) => Reject::AddressTaken,
            LoopRewriteBoundaryError::Output(_) => Reject::ScalarShape,
        })?;
    let Statement::Assign { place: output, .. } = &latch.output else {
        return Err(Reject::LatchShape);
    };
    let grouped = GroupedRowLaneAccesses::analyze(
        analyses.alias(),
        output,
        &[
            (&predicate.inputs.0, &predicate.inputs.1),
            (&reduction.product_lhs, &reduction.product_rhs),
        ],
        &defined,
        outer_guard.induction,
        inner_guard.induction,
        GROUPED_LANE_STEP,
        ScalarType::I32,
    )
    .ok_or(Reject::Dependence)?;
    let [predicate_roles, reduction_roles] = grouped.roles.as_slice() else {
        return Err(Reject::Dependence);
    };
    if !have_same_static_index_domain(
        function,
        analyses.alias(),
        objects,
        &predicate_roles.common_access,
        &reduction_roles.common_access,
    ) {
        return Err(Reject::Dependence);
    }
    let lane_stride = predicate_roles.lane_stride.min(reduction_roles.lane_stride);
    if lane_stride <= 1 {
        return Err(Reject::Dependence);
    }

    let mut mandatory_distinct = vec![
        outer_guard.induction,
        inner_guard.induction,
        accumulator,
        reduction.product,
        reduction.accumulate_temp,
        *inner_update_temp,
        latch.update_temp,
        outer_guard.comparison,
        inner_guard.comparison,
    ];
    mandatory_distinct.extend(predicate.locals.iter().copied());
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

    let Some(bound) = i32_constant(&outer_guard.bound)
        .filter(|bound| *bound >= MIN_BRANCH_JAM_QUAD_TRIP_COUNT && lane_stride >= 4)
    else {
        return Err(Reject::Domain);
    };
    let original_peak = peak_integer_pressure(function, cfg, &outer_blocks);
    if !loop_integer_pressure_fits(original_peak, MAX_NEW_BRANCH_JAM_QUAD_INTEGER_LIVE) {
        return Err(Reject::Pressure);
    }

    let selected = reduction
        .statement_indices
        .iter()
        .map(|index| {
            function
                .blocks
                .get(diamond.update)
                .and_then(|block| block.statements.get(*index))
                .cloned()
                .ok_or(Reject::BodyShape)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(GroupedLaneSchedule {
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
            selected,
            base_limit: bound.checked_sub(3).ok_or(Reject::Domain)?,
        },
        inner_update,
        output: latch.output,
        promotions: vec![
            predicate_roles.common.clone(),
            reduction_roles.common.clone(),
        ],
    })
}

fn match_predicate(
    function: &MirFunction,
    block: BasicBlockId,
    terminator_condition: LocalId,
) -> Result<Predicate, Reject> {
    let block = function.blocks.get(block).ok_or(Reject::PredicateShape)?;
    if block.statements.is_empty() || block.statements.len() > MAX_BRANCH_JAM_PREDICATE_STATEMENTS {
        return Err(Reject::PredicateShape);
    }

    let transfer = ScalarBlockTransfer::analyze_with_memory_inputs(function, block)
        .ok_or(Reject::PredicateShape)?;
    let condition = transfer
        .output(terminator_condition)
        .ok_or(Reject::PredicateShape)?;
    if !matches!(
        transfer.value(condition),
        ScalarValue::Binary { op, .. } if is_comparison(op)
    ) || transfer.input_locals().next().is_some()
    {
        return Err(Reject::PredicateShape);
    }
    let inputs = transfer.memory_inputs().cloned().collect::<Vec<_>>();
    let [first, second] = inputs.as_slice() else {
        return Err(Reject::PredicateShape);
    };
    if !matches!(first, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
        || !matches!(second, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
    {
        return Err(Reject::PredicateShape);
    }
    let mut locals = transfer.defined_locals().collect::<Vec<_>>();
    locals.sort_by_key(|local| local.raw());

    Ok(Predicate {
        statements: block.statements.clone(),
        locals,
        inputs: (first.clone(), second.clone()),
        condition: terminator_condition,
    })
}

const fn is_comparison(op: MirBinaryOp) -> bool {
    matches!(
        op,
        MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge
    )
}

fn match_reduction(
    function: &MirFunction,
    alias: &AliasFacts,
    local_counts: &LocalAccessCounts,
    block: BasicBlockId,
) -> Option<MultiplyAddReduction> {
    let block = function.blocks.get(block)?;
    let reduction = find_multiply_add_reduction(block)?;
    (!block
        .statements
        .iter()
        .enumerate()
        .any(|(index, statement)| {
            !reduction.statement_indices.contains(&index)
                && !unobservable_copy(statement, alias, local_counts)
        }))
    .then_some(reduction)
}

fn match_inner_update(
    function: &MirFunction,
    alias: &AliasFacts,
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
                    && !unobservable_copy(statement, alias, local_counts)
            })
    {
        return None;
    }
    Some(update)
}

fn unobservable_copy(
    statement: &Statement,
    alias: &AliasFacts,
    local_counts: &LocalAccessCounts,
) -> bool {
    assigned_copy(statement).is_some_and(|(destination, _)| {
        local_counts.is_single_def_unused(destination)
            && alias
                .precise_place_key(&Place::Local(destination))
                .is_some()
    })
}
