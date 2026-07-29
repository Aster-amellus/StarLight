use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::affine::{AffineExpr, AffineMemoryAccess};
use crate::mir::analysis::alias::{AliasFacts, explicitly_addressed_locals};
use crate::mir::core::expr::{
    assigned_copy, assigned_i32_add_const as assigned_add_const, assigned_i32_binary, const_i32,
    copied_local, copy_local, local_is_plain_i32, operand_const_i32 as i32_constant,
    operands_are_copied_locals as operands_are_locals,
};
use crate::mir::core::liveness::peak_integer_pressure;
use crate::mir::core::loop_facts::{
    assigned_locals_in_blocks, i32_operand_is_loop_invariant, locals_read_reachable_outside_blocks,
};
use crate::mir::core::loop_shape::{
    CountedLoop, LoopConditionForm, match_accumulator_output_latch,
    match_zero_initialized_accumulator, unique_goto_preheader,
};
use crate::mir::core::remap::{LocalMap, remap_operand, remap_statement};
use crate::mir::core::visit::visit_statement_operands_mut;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

/// Groups four adjacent lanes of a strict branch-controlled integer reduction.
pub struct LoopBranchReductionJam;

// PERF: GreedyRA exposes 25 allocatable integer registers. Keep five registers
// for address lowering and other backend temporaries. The compact first-true
// graph reuses one predicate scratch tuple, while four adjacent address streams
// keep three more lane indices and accumulators live.
const MAX_BRANCH_JAM_INTEGER_PRESSURE: usize = 20;
const MAX_NEW_BRANCH_JAM_QUAD_INTEGER_LIVE: usize = 10;

// PERF: The four-lane schedule keeps the original scalar loop as a bounded
// tail. Require a direct, sufficiently large common trip count so its fixed
// decision-graph cost is amortized without guessing a runtime parameter range.
const MIN_BRANCH_JAM_QUAD_TRIP_COUNT: i32 = 16;
// PERF: The compact state graph clones each predicate into seven blocks.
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
        .run(program, ctx, optimize_function)
    }
}

#[derive(Debug, Clone, Copy)]
enum Reject {
    ControlShape,
    NestShape,
    InitializerShape,
    PredicateShape,
    BodyShape,
    LatchShape,
    ScalarShape,
    Domain,
    Induction,
    Dependence,
    AddressTaken,
    Pressure,
}

impl Reject {
    const fn counter(self) -> &'static str {
        match self {
            Self::ControlShape => "rejected_control_shape",
            Self::NestShape => "rejected_nest_shape",
            Self::InitializerShape => "rejected_initializer_shape",
            Self::PredicateShape => "rejected_predicate_shape",
            Self::BodyShape => "rejected_body_shape",
            Self::LatchShape => "rejected_latch_shape",
            Self::ScalarShape => "rejected_scalar_shape",
            Self::Domain => "rejected_domain",
            Self::Induction => "rejected_induction",
            Self::Dependence => "rejected_dependence",
            Self::AddressTaken => "rejected_address_taken",
            Self::Pressure => "rejected_pressure",
        }
    }
}

#[derive(Clone)]
struct Candidate {
    outer_preheader: BasicBlockId,
    outer_header: BasicBlockId,
    scalar_body: BasicBlockId,
    outer_condition: LocalId,
    outer_induction: LocalId,
    bound: Operand,
    inner_condition_statements: Vec<Statement>,
    inner_condition: LocalId,
    inner_initializers: Vec<Statement>,
    accumulator: LocalId,
    predicate: Predicate,
    reduction: Reduction,
    inner_update: Vec<Statement>,
    output: Statement,
    outer_update_temp: LocalId,
    accesses: CrossedAccesses,
}

#[derive(Clone, Copy)]
struct QuadLane {
    index: LocalId,
    accumulator: LocalId,
}

#[derive(Clone)]
struct Predicate {
    statements: Vec<Statement>,
    locals: Vec<LocalId>,
    inputs: (Operand, Operand),
    condition: LocalId,
}

#[derive(Clone)]
struct Reduction {
    product: LocalId,
    accumulate_temp: LocalId,
}

#[derive(Clone)]
struct CrossedAccesses {
    predicate_common: Operand,
    predicate_lane: Operand,
    reduction_common: Operand,
    reduction_lane: Operand,
    reduction_common_is_lhs: bool,
    lane_stride: usize,
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let loops = analyses.loops();
    let nest = analyses.loop_nest();

    for outer_id in 0..nest.len() {
        let [inner_id] = nest.children(outer_id) else {
            continue;
        };
        if !nest.is_innermost(*inner_id) {
            continue;
        }
        let (Some(outer_loop), Some(inner_loop)) =
            (loops.loops.get(outer_id), loops.loops.get(*inner_id))
        else {
            continue;
        };

        counters.inc("nests_seen");
        match match_candidate(function, analyses, outer_loop, inner_loop) {
            Ok(candidate) => {
                apply_candidate(function, candidate)?;
                counters.inc("rewrites");
                counters.inc("factor_four_rewrites");
                // The loop/dominance snapshot describes the scalar CFG. Stop
                // after one rewrite so a later candidate cannot consume it.
                return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
            }
            Err(reject) => counters.inc(reject.counter()),
        }
    }

    Ok(ChangeSet::none())
}

fn match_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Result<Candidate, Reject> {
    let outer_latch = outer_loop.unique_latch().ok_or(Reject::ControlShape)?;
    let inner_latch = inner_loop.unique_latch().ok_or(Reject::ControlShape)?;
    let cfg = analyses.cfg();
    let outer_preheader =
        unique_goto_preheader(function, cfg, outer_loop).ok_or(Reject::ControlShape)?;
    let inner_preheader =
        unique_goto_preheader(function, cfg, inner_loop).ok_or(Reject::ControlShape)?;
    let outer_guard =
        match_branch_counted_loop(function, analyses, outer_loop).ok_or(Reject::ControlShape)?;
    let inner_guard =
        match_branch_counted_loop(function, analyses, inner_loop).ok_or(Reject::ControlShape)?;

    let diamond = match_diamond(function, inner_guard.body, inner_latch)?;
    if outer_guard.body != inner_preheader
        || inner_guard.exit != outer_latch
        || !matches!(
            function.blocks.get(inner_latch).map(|block| &block.terminator),
            Some(Terminator::Goto(target)) if *target == inner_loop.header
        )
        || !matches!(
            function.blocks.get(outer_latch).map(|block| &block.terminator),
            Some(Terminator::Goto(target)) if *target == outer_loop.header
        )
    {
        return Err(Reject::ControlShape);
    }

    let outer_blocks = outer_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let inner_blocks = inner_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let expected_outer = HashSet::from([
        outer_loop.header,
        inner_preheader,
        inner_loop.header,
        diamond.predicate_block,
        diamond.true_block,
        inner_latch,
        outer_latch,
    ]);
    let expected_inner = HashSet::from([
        inner_loop.header,
        diamond.predicate_block,
        diamond.true_block,
        inner_latch,
    ]);
    if outer_blocks != expected_outer || inner_blocks != expected_inner {
        return Err(Reject::NestShape);
    }

    if outer_guard.bound != inner_guard.bound {
        return Err(Reject::Domain);
    }
    let defined = assigned_locals_in_blocks(function, &outer_blocks).ok_or(Reject::ControlShape)?;
    if !i32_operand_is_loop_invariant(&outer_guard.bound, &defined) {
        return Err(Reject::Domain);
    }
    require_zero_start_unit_induction(&outer_guard, outer_preheader)?;
    require_zero_start_unit_induction(&inner_guard, inner_preheader)?;

    let inner_init =
        match_zero_initialized_accumulator(function, inner_preheader, inner_guard.induction)
            .ok_or(Reject::InitializerShape)?;
    let accumulator = inner_init.accumulator;
    let predicate = match_predicate(function, diamond.predicate_block, diamond.condition)?;
    let reduction = match_reduction(function, diamond.true_block, accumulator)?;
    let inner_update = match_inner_update(function, inner_latch, inner_guard.induction)
        .ok_or(Reject::BodyShape)?;
    let latch =
        match_accumulator_output_latch(function, outer_latch, outer_guard.induction, accumulator)
            .ok_or(Reject::LatchShape)?;

    let reduction_operands = reduction_operands(function, diamond.true_block, reduction.product)
        .ok_or(Reject::BodyShape)?;
    let accesses = match_crossed_matrix_accesses(
        function,
        analyses.alias(),
        &defined,
        outer_guard.induction,
        inner_guard.induction,
        CrossedMatrixPattern {
            predicate_operands: (&predicate.inputs.0, &predicate.inputs.1),
            reduction_operands,
            output_statement: &latch.output,
        },
    )?;

    let inner_update_temp = inner_update
        .first()
        .and_then(assigned_destination)
        .ok_or(Reject::BodyShape)?;
    let mut lane_private = vec![accumulator];
    lane_private.extend(predicate.locals.iter().copied());
    lane_private.extend([
        reduction.product,
        reduction.accumulate_temp,
        inner_update_temp,
    ]);
    // Lane one is moved to fresh locals. An address captured before the loop
    // would still point at lane zero's original local and could observe a
    // different final value indirectly even when no direct live-out exists.
    let address_taken = explicitly_addressed_locals(function);
    if lane_private
        .iter()
        .any(|local| address_taken.contains(local))
    {
        return Err(Reject::AddressTaken);
    }
    if locals_read_reachable_outside_blocks(
        function,
        cfg,
        outer_guard.exit,
        &outer_blocks,
        &lane_private,
    ) {
        return Err(Reject::ScalarShape);
    }

    let mut mandatory_distinct = vec![
        outer_guard.induction,
        inner_guard.induction,
        accumulator,
        reduction.product,
        reduction.accumulate_temp,
        inner_update_temp,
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

    if !i32_constant(&outer_guard.bound)
        .is_some_and(|bound| bound >= MIN_BRANCH_JAM_QUAD_TRIP_COUNT && accesses.lane_stride >= 4)
    {
        return Err(Reject::Domain);
    }
    let original_peak = peak_integer_pressure(function, cfg, &outer_blocks);
    if original_peak.saturating_add(MAX_NEW_BRANCH_JAM_QUAD_INTEGER_LIVE)
        > MAX_BRANCH_JAM_INTEGER_PRESSURE
    {
        return Err(Reject::Pressure);
    }

    let inner_condition_statements = function
        .blocks
        .get(inner_loop.header)
        .map(|block| block.statements.clone())
        .ok_or(Reject::ControlShape)?;

    Ok(Candidate {
        outer_preheader,
        outer_header: outer_loop.header,
        scalar_body: outer_guard.body,
        outer_condition: outer_guard.condition,
        outer_induction: outer_guard.induction,
        bound: outer_guard.bound.clone(),
        inner_condition_statements,
        inner_condition: inner_guard.condition,
        inner_initializers: inner_init.initializers,
        accumulator,
        predicate,
        reduction,
        inner_update,
        output: latch.output,
        outer_update_temp: latch.update_temp,
        accesses,
    })
}

#[derive(Clone, Copy)]
struct Diamond {
    predicate_block: BasicBlockId,
    true_block: BasicBlockId,
    condition: LocalId,
}

fn match_diamond(
    function: &MirFunction,
    predicate_block: BasicBlockId,
    latch: BasicBlockId,
) -> Result<Diamond, Reject> {
    let block = function
        .blocks
        .get(predicate_block)
        .ok_or(Reject::ControlShape)?;
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return Err(Reject::ControlShape);
    };
    if *false_target != latch {
        return Err(Reject::ControlShape);
    }
    let condition = copied_local(discr).ok_or(Reject::PredicateShape)?;
    let true_block = function
        .blocks
        .get(*true_target)
        .ok_or(Reject::ControlShape)?;
    if !matches!(true_block.terminator, Terminator::Goto(target) if target == latch) {
        return Err(Reject::ControlShape);
    }
    Ok(Diamond {
        predicate_block,
        true_block: *true_target,
        condition,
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

    let (core, condition) = match block.statements.split_last() {
        Some((tail, prefix))
            if assigned_copy(tail)
                .is_some_and(|(destination, _)| destination == terminator_condition) =>
        {
            (prefix, terminator_condition)
        }
        Some(_) => (block.statements.as_slice(), terminator_condition),
        None => return Err(Reject::PredicateShape),
    };
    let Some(comparison_statement) = core.last() else {
        return Err(Reject::PredicateShape);
    };
    let Statement::Assign {
        place: Place::Local(comparison),
        rvalue: Rvalue::Binary { op, .. },
    } = comparison_statement
    else {
        return Err(Reject::PredicateShape);
    };
    let condition_matches_comparison = if condition == *comparison {
        terminator_condition == *comparison
    } else {
        block
            .statements
            .last()
            .is_some_and(|last| assigned_copy(last) == Some((terminator_condition, *comparison)))
    };
    if !is_comparison(*op) || !condition_matches_comparison {
        return Err(Reject::PredicateShape);
    }

    let mut locals = Vec::with_capacity(block.statements.len());
    let mut defined = HashSet::new();
    let mut inputs = Vec::new();
    for statement in core {
        let Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::Binary { op, lhs, rhs, ty },
        } = statement
        else {
            return Err(Reject::PredicateShape);
        };
        if *ty != ScalarType::I32
            || !predicate_binary_is_safe(*op, rhs)
            || defined.contains(destination)
            || !local_is_plain_i32(function, *destination)
            || !predicate_operand_is_available(lhs, &defined, &mut inputs)
            || !predicate_operand_is_available(rhs, &defined, &mut inputs)
        {
            return Err(Reject::PredicateShape);
        }
        defined.insert(*destination);
        locals.push(*destination);
    }
    if condition != *comparison {
        if !defined.insert(condition) || !local_is_plain_i32(function, condition) {
            return Err(Reject::PredicateShape);
        }
        locals.push(condition);
    }
    let [first, second] = inputs.as_slice() else {
        return Err(Reject::PredicateShape);
    };

    Ok(Predicate {
        statements: block.statements.clone(),
        locals,
        inputs: (first.clone(), second.clone()),
        condition,
    })
}

fn predicate_binary_is_safe(op: MirBinaryOp, rhs: &Operand) -> bool {
    match op {
        MirBinaryOp::Div | MirBinaryOp::Rem => {
            i32_constant(rhs).is_some_and(|divisor| divisor != 0 && divisor != -1)
        }
        MirBinaryOp::Shl | MirBinaryOp::Shr => {
            i32_constant(rhs).is_some_and(|amount| (0..32).contains(&amount))
        }
        MirBinaryOp::And
        | MirBinaryOp::Or
        | MirBinaryOp::Eq
        | MirBinaryOp::Ne
        | MirBinaryOp::Lt
        | MirBinaryOp::Le
        | MirBinaryOp::Gt
        | MirBinaryOp::Ge
        | MirBinaryOp::Add
        | MirBinaryOp::Sub
        | MirBinaryOp::Mul
        | MirBinaryOp::BitAnd
        | MirBinaryOp::BitOr
        | MirBinaryOp::BitXor => true,
    }
}

fn predicate_operand_is_available(
    operand: &Operand,
    defined: &HashSet<LocalId>,
    inputs: &mut Vec<Operand>,
) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(_)) => true,
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => defined.contains(local),
            Place::Index { .. } => {
                if !inputs.contains(operand) {
                    inputs.push(operand.clone());
                }
                inputs.len() <= 2
            }
            Place::Global(_) | Place::Deref(_) => false,
        },
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => false,
    }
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
    block: BasicBlockId,
    accumulator: LocalId,
) -> Result<Reduction, Reject> {
    let block = function.blocks.get(block).ok_or(Reject::BodyShape)?;
    let [product_statement, add_statement, accumulate_statement] = block.statements.as_slice()
    else {
        return Err(Reject::BodyShape);
    };
    let (product, _, _) =
        assigned_i32_binary(product_statement, MirBinaryOp::Mul).ok_or(Reject::BodyShape)?;
    let (accumulate_temp, lhs, rhs) =
        assigned_i32_binary(add_statement, MirBinaryOp::Add).ok_or(Reject::BodyShape)?;
    if !operands_are_locals(lhs, rhs, accumulator, product)
        || assigned_copy(accumulate_statement) != Some((accumulator, accumulate_temp))
    {
        return Err(Reject::BodyShape);
    }
    Ok(Reduction {
        product,
        accumulate_temp,
    })
}

fn reduction_operands(
    function: &MirFunction,
    block: BasicBlockId,
    product: LocalId,
) -> Option<(&Operand, &Operand)> {
    let block = function.blocks.get(block)?;
    let statement = block.statements.first()?;
    let (destination, lhs, rhs) = assigned_i32_binary(statement, MirBinaryOp::Mul)?;
    (destination == product).then_some((lhs, rhs))
}

fn match_inner_update(
    function: &MirFunction,
    latch: BasicBlockId,
    induction: LocalId,
) -> Option<Vec<Statement>> {
    let block = function.blocks.get(latch)?;
    let [update, copy] = block.statements.as_slice() else {
        return None;
    };
    let (temp, base, amount) = assigned_add_const(update)?;
    if base != induction
        || amount != 1
        || assigned_copy(copy) != Some((induction, temp))
        || !matches!(block.terminator, Terminator::Goto(_))
    {
        return None;
    }
    Some(vec![update.clone(), copy.clone()])
}

struct CrossedMatrixPattern<'a> {
    predicate_operands: (&'a Operand, &'a Operand),
    reduction_operands: (&'a Operand, &'a Operand),
    output_statement: &'a Statement,
}

fn match_crossed_matrix_accesses(
    function: &MirFunction,
    alias: &AliasFacts,
    defined: &HashSet<LocalId>,
    outer_induction: LocalId,
    inner_induction: LocalId,
    pattern: CrossedMatrixPattern<'_>,
) -> Result<CrossedAccesses, Reject> {
    let Statement::Assign { place: output, .. } = pattern.output_statement else {
        return Err(Reject::LatchShape);
    };
    let output = AffineMemoryAccess::from_place(output).ok_or(Reject::LatchShape)?;
    let predicate_lhs = AffineMemoryAccess::from_operand(pattern.predicate_operands.0)
        .ok_or(Reject::PredicateShape)?;
    let predicate_rhs = AffineMemoryAccess::from_operand(pattern.predicate_operands.1)
        .ok_or(Reject::PredicateShape)?;
    let reduction_lhs =
        AffineMemoryAccess::from_operand(pattern.reduction_operands.0).ok_or(Reject::BodyShape)?;
    let reduction_rhs =
        AffineMemoryAccess::from_operand(pattern.reduction_operands.1).ok_or(Reject::BodyShape)?;
    if [
        &output,
        &predicate_lhs,
        &predicate_rhs,
        &reduction_lhs,
        &reduction_rhs,
    ]
    .into_iter()
    .any(|access| !has_static_object_root(function, access))
    {
        return Err(Reject::Dependence);
    }

    for (predicate_common, predicate_lane, predicate_common_is_lhs) in [
        (&predicate_lhs, &predicate_rhs, true),
        (&predicate_rhs, &predicate_lhs, false),
    ] {
        for (reduction_common, reduction_lane, reduction_common_is_lhs) in [
            (&reduction_lhs, &reduction_rhs, true),
            (&reduction_rhs, &reduction_lhs, false),
        ] {
            let Some(lane_stride) = crossed_roles_match(
                &output,
                predicate_common,
                predicate_lane,
                reduction_common,
                reduction_lane,
                defined,
                outer_induction,
                inner_induction,
            ) else {
                continue;
            };
            let output_base = alias.place_base(output.root());
            let first_base = alias.place_base(predicate_common.root());
            let second_base = alias.place_base(predicate_lane.root());
            if !output_base.is_precise()
                || !first_base.is_precise()
                || !second_base.is_precise()
                || output_base == first_base
                || output_base == second_base
                || first_base == second_base
            {
                continue;
            }
            return Ok(CrossedAccesses {
                predicate_common: if predicate_common_is_lhs {
                    pattern.predicate_operands.0.clone()
                } else {
                    pattern.predicate_operands.1.clone()
                },
                predicate_lane: if predicate_common_is_lhs {
                    pattern.predicate_operands.1.clone()
                } else {
                    pattern.predicate_operands.0.clone()
                },
                reduction_common: if reduction_common_is_lhs {
                    pattern.reduction_operands.0.clone()
                } else {
                    pattern.reduction_operands.1.clone()
                },
                reduction_lane: if reduction_common_is_lhs {
                    pattern.reduction_operands.1.clone()
                } else {
                    pattern.reduction_operands.0.clone()
                },
                reduction_common_is_lhs,
                lane_stride,
            });
        }
    }
    Err(Reject::Dependence)
}

#[allow(clippy::too_many_arguments)]
fn crossed_roles_match(
    output: &AffineMemoryAccess,
    predicate_common: &AffineMemoryAccess,
    predicate_lane: &AffineMemoryAccess,
    reduction_common: &AffineMemoryAccess,
    reduction_lane: &AffineMemoryAccess,
    defined: &HashSet<LocalId>,
    outer_induction: LocalId,
    inner_induction: LocalId,
) -> Option<usize> {
    if [
        output,
        predicate_common,
        predicate_lane,
        reduction_common,
        reduction_lane,
    ]
    .into_iter()
    .any(|access| access.element() != ScalarType::I32)
        || predicate_common.root() != reduction_lane.root()
        || predicate_lane.root() != reduction_common.root()
        || output.root() == predicate_common.root()
        || output.root() == predicate_lane.root()
        || output.offset().coeff(outer_induction) != 1
        || output.offset().coeff(inner_induction) != 0
    {
        return None;
    }
    let row = output
        .offset()
        .clone()
        .sub(AffineExpr::term(outer_induction, 1));
    if row.locals().iter().any(|local| defined.contains(local)) {
        return None;
    }
    let common = row.add(AffineExpr::term(inner_induction, 1));
    let lane_stride = predicate_lane.offset().coeff(inner_induction);
    let lane =
        AffineExpr::term(inner_induction, lane_stride).add(AffineExpr::term(outer_induction, 1));
    (lane_stride > 1
        && predicate_common.offset() == &common
        && reduction_common.offset() == &common
        && predicate_lane.offset() == &lane
        && reduction_lane.offset() == &lane)
        .then(|| usize::try_from(lane_stride).ok())
        .flatten()
}

fn has_static_object_root(function: &MirFunction, access: &AffineMemoryAccess) -> bool {
    match access.root() {
        Place::Global(_) => true,
        Place::Local(local) => function.locals.get(*local).is_some_and(|decl| {
            decl.object
                .as_ref()
                .is_some_and(|object| object.element == access.element())
        }),
        Place::Deref(_) | Place::Index { .. } => false,
    }
}

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
    if !function
        .blocks
        .get(candidate.outer_header)
        .is_some_and(|block| {
            matches!(
                &block.terminator,
                Terminator::SwitchBool {
                    discr,
                    true_target,
                    ..
                } if copied_local(discr) == Some(candidate.outer_condition)
                    && *true_target == candidate.scalar_body
            )
        })
    {
        return Err(CompileError::new(
            "internal error: branch-reduction outer header changed before rewrite",
        ));
    }
    apply_quad_candidate(function, &candidate)
}

fn apply_quad_candidate(
    function: &mut MirFunction,
    candidate: &Candidate,
) -> Result<(), CompileError> {
    let bound = i32_constant(&candidate.bound).ok_or_else(|| {
        CompileError::new("internal error: factor-four branch jam lost its constant bound")
    })?;
    let quad_limit = bound.checked_sub(3).ok_or_else(|| {
        CompileError::new("internal error: factor-four branch jam bound underflow")
    })?;

    let lane_one = push_quad_lane(function);
    let lane_two = push_quad_lane(function);
    let lane_three = push_quad_lane(function);
    let shared_predicate_value = push_i32_temp(function);
    let shared_reduction_value = push_i32_temp(function);
    // Output-only indices are deliberately separate from the preheader lane
    // indices. Once loop-reduce has seeded adjacent cursors, this keeps j+1..3
    // from remaining live across the entire hot inner loop.
    let lane_one_output_index = push_i32_temp(function);
    let lane_two_output_index = push_i32_temp(function);
    let lane_three_output_index = push_i32_temp(function);

    let base = function.blocks.next_id().raw();
    let block_id = |offset: u32| {
        base.checked_add(offset)
            .map(BasicBlockId::from_raw)
            .ok_or_else(|| {
                CompileError::new("too many MIR blocks for factor-four branch-reduction jam")
            })
    };
    let quad_guard = block_id(0)?;
    let quad_preheader = block_id(1)?;
    let lane_zero_predicate = block_id(2)?;
    let lane_one_predicate_unloaded = block_id(3)?;
    let lane_one_predicate_loaded = block_id(4)?;
    let lane_two_predicate_unloaded = block_id(5)?;
    let lane_two_predicate_loaded = block_id(6)?;
    let lane_three_predicate_unloaded = block_id(7)?;
    let lane_three_predicate_loaded = block_id(8)?;
    let lane_zero_reduce_load = block_id(9)?;
    let lane_one_reduce_load = block_id(10)?;
    let lane_one_reduce = block_id(11)?;
    let lane_two_reduce_load = block_id(12)?;
    let lane_two_reduce = block_id(13)?;
    let lane_three_reduce_load = block_id(14)?;
    let lane_three_reduce = block_id(15)?;
    let quad_inner_latch = block_id(16)?;
    let quad_outer_latch = block_id(17)?;

    let remap_lane_operands = |lane: QuadLane| {
        let mut map = LocalMap::default();
        map.insert(candidate.outer_induction, lane.index);
        (
            remap_operand(&candidate.accesses.predicate_lane, &map),
            remap_operand(&candidate.accesses.reduction_lane, &map),
        )
    };
    let (lane_one_predicate_operand, lane_one_reduction_operand) = remap_lane_operands(lane_one);
    let (lane_two_predicate_operand, lane_two_reduction_operand) = remap_lane_operands(lane_two);
    let (lane_three_predicate_operand, lane_three_reduction_operand) =
        remap_lane_operands(lane_three);

    let remap_output = |index: LocalId, accumulator: LocalId| {
        let mut map = LocalMap::default();
        map.insert(candidate.outer_induction, index);
        map.insert(candidate.accumulator, accumulator);
        remap_statement(&candidate.output, &map)
    };
    let lane_one_output = remap_output(lane_one_output_index, lane_one.accumulator);
    let lane_two_output = remap_output(lane_two_output_index, lane_two.accumulator);
    let lane_three_output = remap_output(lane_three_output_index, lane_three.accumulator);

    // Reuse one predicate scratch tuple and condition for every lane. Each
    // branch consumes the condition before another lane overwrites it, keeping
    // the three later booleans out of the hot loop's simultaneous live set.
    // The reduction product is a legal comparison scratch because no reduction
    // executes until the current read-only predicate has branched.
    let quad_predicate =
        |lane: Operand| predicate_statements(candidate, copy_local(shared_predicate_value), lane);
    let mut lane_zero_predicate_statements = vec![Statement::Assign {
        place: Place::Local(shared_predicate_value),
        rvalue: Rvalue::Use(candidate.accesses.predicate_common.clone()),
    }];
    lane_zero_predicate_statements
        .extend(quad_predicate(candidate.accesses.predicate_lane.clone()));
    let lane_one_predicate_statements = quad_predicate(lane_one_predicate_operand);
    let lane_two_predicate_statements = quad_predicate(lane_two_predicate_operand);
    let lane_three_predicate_statements = quad_predicate(lane_three_predicate_operand);

    let quad_reduction = |accumulator: LocalId, lane: Operand| {
        reduction_statements(
            candidate,
            accumulator,
            candidate.reduction.product,
            candidate.reduction.accumulate_temp,
            copy_local(shared_reduction_value),
            lane,
        )
    };
    let lane_zero_reduction = quad_reduction(
        candidate.accumulator,
        candidate.accesses.reduction_lane.clone(),
    );
    let lane_one_reduction = quad_reduction(lane_one.accumulator, lane_one_reduction_operand);
    let lane_two_reduction = quad_reduction(lane_two.accumulator, lane_two_reduction_operand);
    let lane_three_reduction = quad_reduction(lane_three.accumulator, lane_three_reduction_operand);
    let shared_reduction_load = Statement::Assign {
        place: Place::Local(shared_reduction_value),
        rvalue: Rvalue::Use(candidate.accesses.reduction_common.clone()),
    };

    // `j < bound - 3` proves all four lanes and the `j + 4` update are in
    // signed-i32 range. The false edge enters the untouched scalar loop, which
    // handles at most three remaining lanes and preserves the original exit.
    function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(candidate.outer_condition),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: copy_local(candidate.outer_induction),
                rhs: const_i32(quad_limit),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.outer_condition),
            false_target: candidate.outer_header,
            true_target: quad_preheader,
        },
    });

    let mut initializers = Vec::with_capacity(candidate.inner_initializers.len() + 6);
    for (destination, amount) in [
        (lane_one.index, 1),
        (lane_two.index, 2),
        (lane_three.index, 3),
    ] {
        initializers.push(Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_local(candidate.outer_induction),
                rhs: const_i32(amount),
                ty: ScalarType::I32,
            },
        });
    }
    initializers.extend(candidate.inner_initializers.clone());
    for accumulator in [
        lane_one.accumulator,
        lane_two.accumulator,
        lane_three.accumulator,
    ] {
        initializers.push(Statement::Assign {
            place: Place::Local(accumulator),
            rvalue: Rvalue::Use(const_i32(0)),
        });
    }
    function.blocks.push(BasicBlock {
        statements: initializers,
        terminator: Terminator::Goto(lane_zero_predicate),
    });

    // PERF: The common bound is a direct constant >= 16 and k starts at zero,
    // so the inner loop has at least one iteration. Rotating its guard into the
    // latch removes one hot control transfer per four-lane outer group.
    // The unloaded/loaded control states duplicate only each bounded predicate,
    // not its reduction body. Thus predicates are evaluated just before their
    // branches instead of keeping four booleans live together. The first true
    // edge performs the only reduction-common load; 0000 performs no load and
    // every other predicate mask performs exactly one.
    function.blocks.push(BasicBlock {
        statements: lane_zero_predicate_statements,
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.predicate.condition),
            false_target: lane_one_predicate_unloaded,
            true_target: lane_zero_reduce_load,
        },
    });
    for (statements, unloaded_false, loaded_false, load, reduce) in [
        (
            lane_one_predicate_statements,
            lane_two_predicate_unloaded,
            lane_two_predicate_loaded,
            lane_one_reduce_load,
            lane_one_reduce,
        ),
        (
            lane_two_predicate_statements,
            lane_three_predicate_unloaded,
            lane_three_predicate_loaded,
            lane_two_reduce_load,
            lane_two_reduce,
        ),
        (
            lane_three_predicate_statements,
            quad_inner_latch,
            quad_inner_latch,
            lane_three_reduce_load,
            lane_three_reduce,
        ),
    ] {
        function.blocks.push(BasicBlock {
            statements: statements.clone(),
            terminator: Terminator::SwitchBool {
                discr: copy_local(candidate.predicate.condition),
                false_target: unloaded_false,
                true_target: load,
            },
        });
        function.blocks.push(BasicBlock {
            statements,
            terminator: Terminator::SwitchBool {
                discr: copy_local(candidate.predicate.condition),
                false_target: loaded_false,
                true_target: reduce,
            },
        });
    }

    let mut lane_zero_load_and_reduce = vec![shared_reduction_load.clone()];
    lane_zero_load_and_reduce.extend(lane_zero_reduction);
    function.blocks.push(BasicBlock {
        statements: lane_zero_load_and_reduce,
        terminator: Terminator::Goto(lane_one_predicate_loaded),
    });
    for (reduction_block, reduction, next) in [
        (
            lane_one_reduce,
            lane_one_reduction,
            lane_two_predicate_loaded,
        ),
        (
            lane_two_reduce,
            lane_two_reduction,
            lane_three_predicate_loaded,
        ),
        (lane_three_reduce, lane_three_reduction, quad_inner_latch),
    ] {
        function.blocks.push(BasicBlock {
            statements: vec![shared_reduction_load.clone()],
            terminator: Terminator::Goto(reduction_block),
        });
        function.blocks.push(BasicBlock {
            statements: reduction,
            terminator: Terminator::Goto(next),
        });
    }

    let mut inner_latch = candidate.inner_update.clone();
    inner_latch.extend(candidate.inner_condition_statements.clone());
    function.blocks.push(BasicBlock {
        statements: inner_latch,
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.inner_condition),
            false_target: quad_outer_latch,
            true_target: lane_zero_predicate,
        },
    });

    let mut outer_latch = Vec::with_capacity(9);
    for (destination, amount) in [
        (lane_one_output_index, 1),
        (lane_two_output_index, 2),
        (lane_three_output_index, 3),
    ] {
        outer_latch.push(Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_local(candidate.outer_induction),
                rhs: const_i32(amount),
                ty: ScalarType::I32,
            },
        });
    }
    outer_latch.extend([
        candidate.output.clone(),
        lane_one_output,
        lane_two_output,
        lane_three_output,
        Statement::Assign {
            place: Place::Local(candidate.outer_update_temp),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_local(candidate.outer_induction),
                rhs: const_i32(4),
                ty: ScalarType::I32,
            },
        },
        Statement::Assign {
            place: Place::Local(candidate.outer_induction),
            rvalue: Rvalue::Use(copy_local(candidate.outer_update_temp)),
        },
    ]);
    function.blocks.push(BasicBlock {
        statements: outer_latch,
        terminator: Terminator::Goto(quad_guard),
    });

    let outer_preheader = function
        .blocks
        .get_mut(candidate.outer_preheader)
        .ok_or_else(|| CompileError::new("internal error: missing branch-jam outer preheader"))?;
    let Terminator::Goto(target) = &mut outer_preheader.terminator else {
        return Err(CompileError::new(
            "internal error: branch-jam outer preheader is no longer direct",
        ));
    };
    if *target != candidate.outer_header {
        return Err(CompileError::new(
            "internal error: branch-jam outer preheader target changed before rewrite",
        ));
    }
    *target = quad_guard;
    Ok(())
}

fn push_quad_lane(function: &mut MirFunction) -> QuadLane {
    QuadLane {
        index: push_i32_temp(function),
        accumulator: push_i32_temp(function),
    }
}

fn predicate_statements(candidate: &Candidate, common: Operand, lane: Operand) -> Vec<Statement> {
    let mut statements = candidate.predicate.statements.clone();
    for statement in &mut statements {
        visit_statement_operands_mut(statement, &mut |operand| {
            if *operand == candidate.accesses.predicate_common {
                *operand = common.clone();
            } else if *operand == candidate.accesses.predicate_lane {
                *operand = lane.clone();
            }
        });
    }
    statements
}

fn reduction_statements(
    candidate: &Candidate,
    accumulator: LocalId,
    product: LocalId,
    accumulate_temp: LocalId,
    common: Operand,
    lane: Operand,
) -> Vec<Statement> {
    let (lhs, rhs) = if candidate.accesses.reduction_common_is_lhs {
        (common, lane)
    } else {
        (lane, common)
    };
    vec![
        Statement::Assign {
            place: Place::Local(product),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
        },
        Statement::Assign {
            place: Place::Local(accumulate_temp),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_local(accumulator),
                rhs: copy_local(product),
                ty: ScalarType::I32,
            },
        },
        Statement::Assign {
            place: Place::Local(accumulator),
            rvalue: Rvalue::Use(copy_local(accumulate_temp)),
        },
    ]
}

fn match_branch_counted_loop(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
) -> Option<CountedLoop> {
    let counted = analyses.exact_forward_lt_loop(function, natural_loop)?;
    (counted.condition_form != LoopConditionForm::NeZero
        && (counted.condition_form == LoopConditionForm::Direct
            || counted.condition != counted.comparison))
        .then_some(counted)
}

fn require_zero_start_unit_induction(
    counted: &CountedLoop,
    preheader: BasicBlockId,
) -> Result<(), Reject> {
    if !counted.has_zero_start_unit_step_from(preheader) {
        return Err(Reject::Induction);
    }
    Ok(())
}

fn assigned_destination(statement: &Statement) -> Option<LocalId> {
    let Statement::Assign {
        place: Place::Local(local),
        ..
    } = statement
    else {
        return None;
    };
    Some(*local)
}

fn push_i32_temp(function: &mut MirFunction) -> LocalId {
    function.locals.push(LocalDecl {
        name: None,
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}
