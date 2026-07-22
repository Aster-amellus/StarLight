use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::alias::{AliasFacts, MemoryBase};
use crate::mir::analysis::scev::{ScevAnalysis, ScevValue};
use crate::mir::core::expr::{const_i32, copy_local};
use crate::mir::core::liveness::peak_integer_pressure;
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::remap::{LocalMap, remap_operand, remap_statement};
use crate::mir::core::visit::{statement_reads_local, terminator_reads_local};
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

/// Pairs adjacent output lanes of a strict branch-controlled integer reduction.
pub struct LoopBranchReductionJam;

// PERF: GreedyRA exposes 25 allocatable integer registers. Keep five registers
// for address lowering and other backend temporaries. The pair schedule adds a
// second accumulator/lane index plus bounded predicate/product state; the quad
// schedule keeps two more lane indices and accumulators live. Its compact
// first-true graph reuses one predicate scratch tuple, but the extra address
// streams still need three more registers than the pair schedule.
const MAX_BRANCH_JAM_INTEGER_PRESSURE: usize = 20;
const MAX_NEW_BRANCH_JAM_PAIR_INTEGER_LIVE: usize = 7;
const MAX_NEW_BRANCH_JAM_QUAD_INTEGER_LIVE: usize = 10;

// PERF: The four-lane schedule keeps the original scalar loop as a bounded
// tail. Require a direct, sufficiently large common trip count so its fixed
// decision-graph cost is amortized without guessing a runtime parameter range.
const MIN_BRANCH_JAM_QUAD_TRIP_COUNT: i32 = 16;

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
    factor: JamFactor,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JamFactor {
    Pair,
    Quad,
}

#[derive(Clone, Copy)]
struct QuadLane {
    index: LocalId,
    accumulator: LocalId,
}

#[derive(Clone)]
struct Predicate {
    product: LocalId,
    remainder: LocalId,
    comparison: LocalId,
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
    predicate_common_is_lhs: bool,
    reduction_common: Operand,
    reduction_lane: Operand,
    reduction_common_is_lhs: bool,
    row_stride: usize,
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
                let factor = candidate.factor;
                apply_candidate(function, candidate)?;
                counters.inc("rewrites");
                counters.inc(match factor {
                    JamFactor::Pair => "factor_two_rewrites",
                    JamFactor::Quad => "factor_four_rewrites",
                });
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
    let cfg = analyses.cfg();
    let outer_preheader =
        unique_goto_preheader(function, cfg, outer_loop).ok_or(Reject::ControlShape)?;
    let inner_preheader =
        unique_goto_preheader(function, cfg, inner_loop).ok_or(Reject::ControlShape)?;
    let outer_guard = match_loop_guard(function, outer_loop.header).ok_or(Reject::ControlShape)?;
    let inner_guard = match_loop_guard(function, inner_loop.header).ok_or(Reject::ControlShape)?;

    let diamond = match_diamond(function, inner_guard.body, inner_loop.latch)?;
    if outer_guard.body != inner_preheader
        || inner_guard.exit != outer_loop.latch
        || !matches!(
            function.blocks.get(inner_loop.latch).map(|block| &block.terminator),
            Some(Terminator::Goto(target)) if *target == inner_loop.header
        )
        || !matches!(
            function.blocks.get(outer_loop.latch).map(|block| &block.terminator),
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
        inner_loop.latch,
        outer_loop.latch,
    ]);
    let expected_inner = HashSet::from([
        inner_loop.header,
        diamond.predicate_block,
        diamond.true_block,
        inner_loop.latch,
    ]);
    if outer_blocks != expected_outer || inner_blocks != expected_inner {
        return Err(Reject::NestShape);
    }

    if outer_guard.bound != inner_guard.bound {
        return Err(Reject::Domain);
    }
    let defined = defined_locals(function, &outer_blocks);
    if !operand_is_loop_invariant(&outer_guard.bound, &defined) {
        return Err(Reject::Domain);
    }
    require_unit_induction(
        analyses.scev(),
        outer_loop,
        outer_guard.induction,
        outer_preheader,
        function,
    )?;
    require_unit_induction(
        analyses.scev(),
        inner_loop,
        inner_guard.induction,
        inner_preheader,
        function,
    )?;

    let (inner_initializers, accumulator) =
        match_inner_initializers(function, inner_preheader, inner_guard.induction)
            .ok_or(Reject::InitializerShape)?;
    let predicate = match_predicate(function, diamond.predicate_block, diamond.condition)?;
    let reduction = match_reduction(function, diamond.true_block, accumulator)?;
    let inner_update = match_inner_update(function, inner_loop.latch, inner_guard.induction)
        .ok_or(Reject::BodyShape)?;
    let latch = match_outer_latch(
        function,
        outer_loop.latch,
        outer_guard.induction,
        accumulator,
    )
    .ok_or(Reject::LatchShape)?;

    let predicate_operands =
        predicate_operands(function, diamond.predicate_block, predicate.product)
            .ok_or(Reject::PredicateShape)?;
    let reduction_operands = reduction_operands(function, diamond.true_block, reduction.product)
        .ok_or(Reject::BodyShape)?;
    let accesses = match_crossed_matrix_accesses(
        function,
        analyses.alias(),
        &defined,
        outer_guard.induction,
        inner_guard.induction,
        CrossedMatrixPattern {
            predicate_operands,
            reduction_operands,
            output_statement: &latch.output,
        },
    )?;

    let inner_update_temp = inner_update
        .first()
        .and_then(assigned_destination)
        .ok_or(Reject::BodyShape)?;
    let lane_private = [
        accumulator,
        predicate.product,
        predicate.remainder,
        predicate.comparison,
        predicate.condition,
        reduction.product,
        reduction.accumulate_temp,
        inner_update_temp,
    ];
    // Lane one is moved to fresh locals. An address captured before the loop
    // would still point at lane zero's original local and could observe a
    // different final value indirectly even when no direct live-out exists.
    if lane_private
        .iter()
        .any(|local| local_address_is_taken(function, *local))
    {
        return Err(Reject::AddressTaken);
    }
    if lane_private_value_is_read_after_loop(
        function,
        cfg,
        outer_guard.exit,
        &outer_blocks,
        &lane_private,
    ) {
        return Err(Reject::ScalarShape);
    }

    let mandatory_distinct = [
        outer_guard.induction,
        inner_guard.induction,
        accumulator,
        predicate.product,
        predicate.remainder,
        predicate.comparison,
        reduction.product,
        reduction.accumulate_temp,
        inner_update_temp,
        latch.outer_update_temp,
        outer_guard.comparison,
        inner_guard.comparison,
    ];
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
        (predicate.condition, predicate.comparison),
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

    let original_peak = peak_integer_pressure(function, cfg, &outer_blocks);
    if original_peak.saturating_add(MAX_NEW_BRANCH_JAM_PAIR_INTEGER_LIVE)
        > MAX_BRANCH_JAM_INTEGER_PRESSURE
    {
        return Err(Reject::Pressure);
    }
    let factor = if i32_constant(&outer_guard.bound)
        .is_some_and(|bound| bound >= MIN_BRANCH_JAM_QUAD_TRIP_COUNT && accesses.row_stride >= 4)
        && original_peak.saturating_add(MAX_NEW_BRANCH_JAM_QUAD_INTEGER_LIVE)
            <= MAX_BRANCH_JAM_INTEGER_PRESSURE
    {
        JamFactor::Quad
    } else {
        JamFactor::Pair
    };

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
        bound: outer_guard.bound,
        inner_condition_statements,
        inner_condition: inner_guard.condition,
        inner_initializers,
        accumulator,
        predicate,
        reduction,
        inner_update,
        output: latch.output,
        outer_update_temp: latch.outer_update_temp,
        accesses,
        factor,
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
    let [
        product_statement,
        remainder_statement,
        comparison_statement,
        tail @ ..,
    ] = block.statements.as_slice()
    else {
        return Err(Reject::PredicateShape);
    };
    let (product, _, _) =
        assigned_i32_binary(product_statement, MirBinaryOp::Mul).ok_or(Reject::PredicateShape)?;
    let (remainder, remainder_lhs, remainder_rhs) =
        assigned_i32_binary(remainder_statement, MirBinaryOp::Rem).ok_or(Reject::PredicateShape)?;
    if copied_local(remainder_lhs) != Some(product) || i32_constant(remainder_rhs) != Some(2) {
        return Err(Reject::PredicateShape);
    }
    let (comparison, comparison_lhs, comparison_rhs) =
        assigned_i32_binary(comparison_statement, MirBinaryOp::Eq).ok_or(Reject::PredicateShape)?;
    if !((copied_local(comparison_lhs) == Some(remainder)
        && i32_constant(comparison_rhs) == Some(0))
        || (copied_local(comparison_rhs) == Some(remainder)
            && i32_constant(comparison_lhs) == Some(0)))
    {
        return Err(Reject::PredicateShape);
    }
    let condition = match tail {
        [] if terminator_condition == comparison => comparison,
        [copy] if assigned_copy(copy) == Some((terminator_condition, comparison)) => {
            terminator_condition
        }
        _ => return Err(Reject::PredicateShape),
    };
    Ok(Predicate {
        product,
        remainder,
        comparison,
        condition,
    })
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

fn predicate_operands(
    function: &MirFunction,
    block: BasicBlockId,
    product: LocalId,
) -> Option<(&Operand, &Operand)> {
    let block = function.blocks.get(block)?;
    let statement = block.statements.first()?;
    let (destination, lhs, rhs) = assigned_i32_binary(statement, MirBinaryOp::Mul)?;
    (destination == product).then_some((lhs, rhs))
}

fn reduction_operands(
    function: &MirFunction,
    block: BasicBlockId,
    product: LocalId,
) -> Option<(&Operand, &Operand)> {
    predicate_operands(function, block, product)
}

fn match_inner_initializers(
    function: &MirFunction,
    preheader: BasicBlockId,
    induction: LocalId,
) -> Option<(Vec<Statement>, LocalId)> {
    let block = function.blocks.get(preheader)?;
    let [induction_init, accumulator_init] = block.statements.as_slice() else {
        return None;
    };
    if assigned_i32_const(induction_init) != Some((induction, 0)) {
        return None;
    }
    let (accumulator, value) = assigned_i32_const(accumulator_init)?;
    if accumulator == induction || value != 0 {
        return None;
    }
    matches!(block.terminator, Terminator::Goto(_)).then_some((
        vec![induction_init.clone(), accumulator_init.clone()],
        accumulator,
    ))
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

#[derive(Clone)]
struct OuterLatch {
    output: Statement,
    outer_update_temp: LocalId,
}

fn match_outer_latch(
    function: &MirFunction,
    latch: BasicBlockId,
    induction: LocalId,
    accumulator: LocalId,
) -> Option<OuterLatch> {
    let block = function.blocks.get(latch)?;
    let [output, update, copy] = block.statements.as_slice() else {
        return None;
    };
    let Statement::Assign {
        place: Place::Index { .. },
        rvalue: Rvalue::Use(value),
    } = output
    else {
        return None;
    };
    if copied_local(value) != Some(accumulator) {
        return None;
    }
    let (outer_update_temp, base, amount) = assigned_add_const(update)?;
    if base != induction
        || amount != 1
        || assigned_copy(copy) != Some((induction, outer_update_temp))
    {
        return None;
    }
    Some(OuterLatch {
        output: output.clone(),
        outer_update_temp,
    })
}

#[derive(Clone)]
struct MatrixAccess {
    root: Place,
    row: Operand,
    column: Operand,
    row_stride: usize,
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
    let output = matrix_access_from_place(function, output).ok_or(Reject::LatchShape)?;
    let predicate_lhs = matrix_access_from_operand(function, pattern.predicate_operands.0)
        .ok_or(Reject::PredicateShape)?;
    let predicate_rhs = matrix_access_from_operand(function, pattern.predicate_operands.1)
        .ok_or(Reject::PredicateShape)?;
    let reduction_lhs = matrix_access_from_operand(function, pattern.reduction_operands.0)
        .ok_or(Reject::BodyShape)?;
    let reduction_rhs = matrix_access_from_operand(function, pattern.reduction_operands.1)
        .ok_or(Reject::BodyShape)?;

    for (predicate_common, predicate_lane, predicate_common_is_lhs) in [
        (&predicate_lhs, &predicate_rhs, true),
        (&predicate_rhs, &predicate_lhs, false),
    ] {
        for (reduction_common, reduction_lane, reduction_common_is_lhs) in [
            (&reduction_lhs, &reduction_rhs, true),
            (&reduction_rhs, &reduction_lhs, false),
        ] {
            if !crossed_roles_match(
                &output,
                predicate_common,
                predicate_lane,
                reduction_common,
                reduction_lane,
                defined,
                outer_induction,
                inner_induction,
            ) {
                continue;
            }
            let output_base = alias.place_base(&output.root);
            let first_base = alias.place_base(&predicate_common.root);
            let second_base = alias.place_base(&predicate_lane.root);
            if !precise_base(output_base)
                || !precise_base(first_base)
                || !precise_base(second_base)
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
                predicate_common_is_lhs,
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
                row_stride: output.row_stride,
            });
        }
    }
    Err(Reject::Dependence)
}

#[allow(clippy::too_many_arguments)]
fn crossed_roles_match(
    output: &MatrixAccess,
    predicate_common: &MatrixAccess,
    predicate_lane: &MatrixAccess,
    reduction_common: &MatrixAccess,
    reduction_lane: &MatrixAccess,
    defined: &HashSet<LocalId>,
    outer_induction: LocalId,
    inner_induction: LocalId,
) -> bool {
    let stride = output.row_stride;
    stride > 1
        && predicate_common.row_stride == stride
        && predicate_lane.row_stride == stride
        && reduction_common.row_stride == stride
        && reduction_lane.row_stride == stride
        && predicate_common.root == reduction_lane.root
        && predicate_lane.root == reduction_common.root
        && output.root != predicate_common.root
        && output.root != predicate_lane.root
        && output.row == predicate_common.row
        && output.row == reduction_common.row
        && copied_local(&output.column) == Some(outer_induction)
        && copied_local(&predicate_common.column) == Some(inner_induction)
        && copied_local(&predicate_lane.row) == Some(inner_induction)
        && copied_local(&predicate_lane.column) == Some(outer_induction)
        && copied_local(&reduction_common.column) == Some(inner_induction)
        && copied_local(&reduction_lane.row) == Some(inner_induction)
        && copied_local(&reduction_lane.column) == Some(outer_induction)
        && operand_is_loop_invariant(&output.row, defined)
}

fn matrix_access_from_operand(function: &MirFunction, operand: &Operand) -> Option<MatrixAccess> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    matrix_access_from_place(function, place)
}

fn matrix_access_from_place(function: &MirFunction, place: &Place) -> Option<MatrixAccess> {
    let Place::Index {
        base,
        index: column,
        stride: 1,
        element: ScalarType::I32,
    } = place
    else {
        return None;
    };
    let Place::Index {
        base: root,
        index: row,
        stride: row_stride,
        element: ScalarType::I32,
    } = base.as_ref()
    else {
        return None;
    };
    let root_is_distinct_object = match root.as_ref() {
        Place::Global(_) => true,
        Place::Local(local) => function.locals.get(*local).is_some_and(|decl| {
            decl.object.as_ref().is_some_and(|object| {
                object.element == ScalarType::I32
                    && object.dims.as_slice().get(1) == Some(row_stride)
                    && object.dims.len() == 2
            })
        }),
        Place::Deref(_) | Place::Index { .. } => false,
    };
    // A non-object local may hold the same pointer value as another local even
    // when their LocalIds differ. Requiring a real local array object prevents
    // the alias proof below from mistaking pointer identity for storage identity.
    if !root_is_distinct_object || !simple_i32_index(row) || !simple_i32_index(column) {
        return None;
    }
    Some(MatrixAccess {
        root: root.as_ref().clone(),
        row: row.clone(),
        column: column.clone(),
        row_stride: *row_stride,
    })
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

    if candidate.factor == JamFactor::Quad {
        return apply_quad_candidate(function, &candidate);
    }

    let lane_one_index = push_i32_temp(function);
    let lane_one_accumulator = push_i32_temp(function);
    let shared_predicate_value = push_i32_temp(function);
    let lane_one_predicate_product = push_i32_temp(function);
    let lane_one_remainder = push_i32_temp(function);
    let lane_one_condition = push_i32_temp(function);
    let shared_reduction_value = push_i32_temp(function);
    let lane_one_product = push_i32_temp(function);
    let lane_one_accumulate = push_i32_temp(function);

    let base = function.blocks.next_id().raw();
    let block_id = |offset: u32| {
        base.checked_add(offset)
            .map(BasicBlockId::from_raw)
            .ok_or_else(|| CompileError::new("too many MIR blocks for branch-reduction jam"))
    };
    let pair_guard = block_id(0)?;
    let pair_preheader = block_id(1)?;
    let pair_inner_header = block_id(2)?;
    let lane_zero_predicate = block_id(3)?;
    let lane_zero_reduce = block_id(4)?;
    let lane_one_predicate_shared = block_id(5)?;
    let lane_one_predicate_unshared = block_id(6)?;
    let lane_one_reduce_shared = block_id(7)?;
    let lane_one_reduce_load = block_id(8)?;
    let pair_inner_latch = block_id(9)?;
    let pair_outer_latch = block_id(10)?;

    let mut lane_map = LocalMap::default();
    lane_map.insert(candidate.outer_induction, lane_one_index);
    lane_map.insert(candidate.accumulator, lane_one_accumulator);
    let lane_one_predicate_operand = remap_operand(&candidate.accesses.predicate_lane, &lane_map);
    let lane_one_reduction_operand = remap_operand(&candidate.accesses.reduction_lane, &lane_map);
    let lane_one_output = remap_statement(&candidate.output, &lane_map);

    let lane_zero_predicate_statements = predicate_statements(
        &candidate,
        candidate.predicate.product,
        candidate.predicate.remainder,
        candidate.predicate.comparison,
        Some(candidate.predicate.condition),
        copy_local(shared_predicate_value),
        candidate.accesses.predicate_lane.clone(),
    );
    let lane_one_predicate_statements = predicate_statements(
        &candidate,
        lane_one_predicate_product,
        lane_one_remainder,
        lane_one_condition,
        None,
        copy_local(shared_predicate_value),
        lane_one_predicate_operand,
    );
    let lane_zero_reduction_statements = reduction_statements(
        &candidate,
        candidate.accumulator,
        candidate.reduction.product,
        candidate.reduction.accumulate_temp,
        copy_local(shared_reduction_value),
        candidate.accesses.reduction_lane.clone(),
    );
    let lane_one_reduction_statements = reduction_statements(
        &candidate,
        lane_one_accumulator,
        lane_one_product,
        lane_one_accumulate,
        copy_local(shared_reduction_value),
        lane_one_reduction_operand,
    );

    let shared_predicate_load = Statement::Assign {
        place: Place::Local(shared_predicate_value),
        rvalue: Rvalue::Use(candidate.accesses.predicate_common.clone()),
    };
    let shared_reduction_load = Statement::Assign {
        place: Place::Local(shared_reduction_value),
        rvalue: Rvalue::Use(candidate.accesses.reduction_common.clone()),
    };
    let mut pair_initializers = candidate.inner_initializers.clone();
    pair_initializers.push(Statement::Assign {
        place: Place::Local(lane_one_accumulator),
        rvalue: Rvalue::Use(const_i32(0)),
    });

    // PERF: Two adjacent output lanes share the j-independent predicate load,
    // one inner guard/backedge, and the reduction-common load whenever either
    // predicate is true. The split lane-one blocks deliberately avoid loading
    // that reduction operand on the both-false path. Exact crossed-base and
    // pure-diamond checks above make all moved operations read-only.
    //
    // Keep the original outer header in front of this pair guard. Its `j < n`
    // edge proves `j <= i32::MAX - 1` before evaluating `j + 1`; a successful
    // pair guard further proves the later `j + 2` update cannot overflow. The
    // false edge enters the original scalar body, which remains the odd tail.
    function.blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(lane_one_index),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_local(candidate.outer_induction),
                    rhs: const_i32(1),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(lane_one_condition),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: copy_local(lane_one_index),
                    rhs: candidate.bound.clone(),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(lane_one_condition),
            false_target: candidate.scalar_body,
            true_target: pair_preheader,
        },
    });
    function.blocks.push(BasicBlock {
        statements: pair_initializers,
        terminator: Terminator::Goto(pair_inner_header),
    });
    function.blocks.push(BasicBlock {
        statements: candidate.inner_condition_statements.clone(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.inner_condition),
            false_target: pair_outer_latch,
            true_target: lane_zero_predicate,
        },
    });
    let mut first_predicate = vec![shared_predicate_load.clone()];
    first_predicate.extend(lane_zero_predicate_statements);
    function.blocks.push(BasicBlock {
        statements: first_predicate,
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.predicate.condition),
            false_target: lane_one_predicate_unshared,
            true_target: lane_zero_reduce,
        },
    });
    let mut first_reduction = vec![shared_reduction_load.clone()];
    first_reduction.extend(lane_zero_reduction_statements);
    function.blocks.push(BasicBlock {
        statements: first_reduction,
        terminator: Terminator::Goto(lane_one_predicate_shared),
    });
    function.blocks.push(BasicBlock {
        statements: lane_one_predicate_statements.clone(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(lane_one_condition),
            false_target: pair_inner_latch,
            true_target: lane_one_reduce_shared,
        },
    });
    function.blocks.push(BasicBlock {
        statements: lane_one_predicate_statements,
        terminator: Terminator::SwitchBool {
            discr: copy_local(lane_one_condition),
            false_target: pair_inner_latch,
            true_target: lane_one_reduce_load,
        },
    });
    function.blocks.push(BasicBlock {
        statements: lane_one_reduction_statements.clone(),
        terminator: Terminator::Goto(pair_inner_latch),
    });
    let mut second_reduction = vec![shared_reduction_load.clone()];
    second_reduction.extend(lane_one_reduction_statements);
    function.blocks.push(BasicBlock {
        statements: second_reduction,
        terminator: Terminator::Goto(pair_inner_latch),
    });
    function.blocks.push(BasicBlock {
        statements: candidate.inner_update.clone(),
        terminator: Terminator::Goto(pair_inner_header),
    });
    function.blocks.push(BasicBlock {
        statements: vec![
            candidate.output.clone(),
            lane_one_output.clone(),
            Statement::Assign {
                place: Place::Local(candidate.outer_update_temp),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_local(candidate.outer_induction),
                    rhs: const_i32(2),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(candidate.outer_induction),
                rvalue: Rvalue::Use(copy_local(candidate.outer_update_temp)),
            },
        ],
        terminator: Terminator::Goto(candidate.outer_header),
    });

    let outer_header = function
        .blocks
        .get_mut(candidate.outer_header)
        .ok_or_else(|| {
            CompileError::new("internal error: missing branch-reduction outer header")
        })?;
    let Terminator::SwitchBool { true_target, .. } = &mut outer_header.terminator else {
        return Err(CompileError::new(
            "internal error: branch-reduction outer guard is no longer conditional",
        ));
    };
    *true_target = pair_guard;
    Ok(())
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
    let quad_predicate = |lane: Operand| {
        predicate_statements(
            candidate,
            candidate.predicate.product,
            candidate.predicate.remainder,
            candidate.reduction.product,
            Some(candidate.predicate.condition),
            copy_local(shared_predicate_value),
            lane,
        )
    };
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
    // The unloaded/loaded control states duplicate only each short parity test,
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

fn predicate_statements(
    candidate: &Candidate,
    product: LocalId,
    remainder: LocalId,
    comparison: LocalId,
    copied_condition: Option<LocalId>,
    common: Operand,
    lane: Operand,
) -> Vec<Statement> {
    let (lhs, rhs) = if candidate.accesses.predicate_common_is_lhs {
        (common, lane)
    } else {
        (lane, common)
    };
    // PERF: For wrapping i32 multiplication, the low product bit is exactly
    // the AND of the operands' low bits. Therefore `(lhs * rhs) % 2 == 0`
    // is equivalent to `((lhs & rhs) & 1) == 0` even for negative operands.
    // Emit the canonical parity form directly because cloned lanes may give
    // the scalar fixed-point pass multiple definitions of the old temporaries.
    let mut statements = vec![
        Statement::Assign {
            place: Place::Local(product),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::BitAnd,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
        },
        Statement::Assign {
            place: Place::Local(remainder),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::BitAnd,
                lhs: copy_local(product),
                rhs: const_i32(1),
                ty: ScalarType::I32,
            },
        },
        Statement::Assign {
            place: Place::Local(comparison),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Eq,
                lhs: copy_local(remainder),
                rhs: const_i32(0),
                ty: ScalarType::I32,
            },
        },
    ];
    if let Some(condition) = copied_condition.filter(|condition| *condition != comparison) {
        statements.push(Statement::Assign {
            place: Place::Local(condition),
            rvalue: Rvalue::Use(copy_local(comparison)),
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

#[derive(Clone)]
struct LoopGuard {
    induction: LocalId,
    comparison: LocalId,
    condition: LocalId,
    bound: Operand,
    body: BasicBlockId,
    exit: BasicBlockId,
}

fn match_loop_guard(function: &MirFunction, header: BasicBlockId) -> Option<LoopGuard> {
    let block = function.blocks.get(header)?;
    let [comparison, tail @ ..] = block.statements.as_slice() else {
        return None;
    };
    let (comparison_result, lhs, rhs) = assigned_i32_binary(comparison, MirBinaryOp::Lt)?;
    let induction = copied_local(lhs)?;
    if !matches!(rhs, Operand::Const(ConstValue::I32(_)) | Operand::Copy(_)) {
        return None;
    }
    let condition = match tail {
        [] => comparison_result,
        [copy]
            if assigned_copy(copy).is_some_and(|(destination, source)| {
                source == comparison_result && destination != comparison_result
            }) =>
        {
            assigned_destination(copy)?
        }
        _ => return None,
    };
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    (copied_local(discr) == Some(condition)).then_some(LoopGuard {
        induction,
        comparison: comparison_result,
        condition,
        bound: rhs.clone(),
        body: *true_target,
        exit: *false_target,
    })
}

fn require_unit_induction(
    scev: &ScevAnalysis,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    preheader: BasicBlockId,
    function: &MirFunction,
) -> Result<(), Reject> {
    let add_rec = scev
        .add_rec(natural_loop.header, induction)
        .ok_or(Reject::Induction)?;
    if add_rec.latch != natural_loop.latch
        || add_rec.step != 1
        || add_rec.start != ScevValue::ConstI32(0)
    {
        return Err(Reject::Induction);
    }
    let block = function.blocks.get(preheader).ok_or(Reject::Induction)?;
    if !block
        .statements
        .iter()
        .any(|statement| assigned_i32_const(statement) == Some((induction, 0)))
    {
        return Err(Reject::Induction);
    }
    Ok(())
}

fn defined_locals(function: &MirFunction, blocks: &HashSet<BasicBlockId>) -> HashSet<LocalId> {
    let mut defined = HashSet::new();
    for block_id in blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            {
                defined.insert(*local);
            }
        }
        if let Terminator::Call {
            destination: Some(Place::Local(local)),
            ..
        } = &block.terminator
        {
            defined.insert(*local);
        }
    }
    defined
}

fn lane_private_value_is_read_after_loop(
    function: &MirFunction,
    cfg: &crate::mir::analysis::Cfg,
    exit: BasicBlockId,
    loop_blocks: &HashSet<BasicBlockId>,
    lane_private: &[LocalId],
) -> bool {
    let mut pending = vec![exit];
    let mut visited = HashSet::new();
    while let Some(block_id) = pending.pop() {
        if !visited.insert(block_id) {
            continue;
        }
        if !loop_blocks.contains(&block_id) {
            let Some(block) = function.blocks.get(block_id) else {
                return true;
            };
            if lane_private.iter().any(|local| {
                block
                    .statements
                    .iter()
                    .any(|statement| statement_reads_local(statement, *local))
                    || terminator_reads_local(&block.terminator, *local)
            }) {
                return true;
            }
        }
        pending.extend(cfg.successors(block_id).iter().copied());
    }
    false
}

fn local_address_is_taken(function: &MirFunction, local: LocalId) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::AddressOf(place),
                    ..
                } if addressed_place_roots_at_local(place, local)
            )
        })
    })
}

fn addressed_place_roots_at_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(root) => *root == local,
        Place::Index { base, .. } => addressed_place_roots_at_local(base, local),
        Place::Global(_) | Place::Deref(_) => false,
    }
}

fn assigned_i32_binary(
    statement: &Statement,
    expected: MirBinaryOp,
) -> Option<(LocalId, &Operand, &Operand)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    (*op == expected).then_some((*destination, lhs, rhs))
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

fn assigned_i32_const(statement: &Statement) -> Option<(LocalId, i32)> {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(value))),
    } = statement
    else {
        return None;
    };
    Some((*local, *value))
}

fn assigned_copy(statement: &Statement) -> Option<(LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue: Rvalue::Use(source),
    } = statement
    else {
        return None;
    };
    Some((*destination, copied_local(source)?))
}

fn assigned_add_const(statement: &Statement) -> Option<(LocalId, LocalId, i32)> {
    let (destination, lhs, rhs) = assigned_i32_binary(statement, MirBinaryOp::Add)?;
    if let (Some(base), Some(amount)) = (copied_local(lhs), i32_constant(rhs)) {
        return Some((destination, base, amount));
    }
    let (Some(base), Some(amount)) = (copied_local(rhs), i32_constant(lhs)) else {
        return None;
    };
    Some((destination, base, amount))
}

fn copied_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

fn i32_constant(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn operands_are_locals(lhs: &Operand, rhs: &Operand, first: LocalId, second: LocalId) -> bool {
    (copied_local(lhs) == Some(first) && copied_local(rhs) == Some(second))
        || (copied_local(lhs) == Some(second) && copied_local(rhs) == Some(first))
}

fn simple_i32_index(operand: &Operand) -> bool {
    matches!(operand, Operand::Const(ConstValue::I32(_))) || copied_local(operand).is_some()
}

fn operand_is_loop_invariant(operand: &Operand, defined: &HashSet<LocalId>) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(_)) => true,
        Operand::Copy(place) => {
            matches!(place.as_ref(), Place::Local(local) if !defined.contains(local))
        }
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => false,
    }
}

fn precise_base(base: MemoryBase) -> bool {
    matches!(base, MemoryBase::Local(_) | MemoryBase::Global(_))
}

fn local_is_plain_i32(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.ty == MirType::I32 && decl.object.is_none())
}

fn push_i32_temp(function: &mut MirFunction) -> LocalId {
    function.locals.push(LocalDecl {
        name: None,
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}
