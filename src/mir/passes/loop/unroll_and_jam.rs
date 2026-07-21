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
use crate::mir::core::visit::{
    statement_reads_local, terminator_reads_local, visit_statement_use_locals,
    visit_terminator_use_locals,
};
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

pub struct LoopUnrollAndJam;

// PERF: GreedyRA exposes 25 allocatable integer registers. Reserve five for
// address lowering, ABI-fixed shuffles, and values introduced after MIR. Four
// adjacent output lanes add three indices, three accumulators, and one shared
// load value; the original product/add temporaries are reused lane by lane.
const MAX_GROUPED_MIR_INTEGER_PRESSURE: usize = 20;
const MAX_NEW_GROUPED_INTEGER_LIVE: usize = 7;
// PERF: The staged guards and the jammed loop's three extra address cursors
// each add at most three integer values at their respective pressure peak;
// row indices die after the cursor seeds are formed. Reserve the same five
// integer registers as the reduction path.
const MAX_NEW_POINTWISE_INTEGER_LIVE: usize = 3;
// PERF: LICM may turn the four lane-private factors plus the shared row value
// into five loop-carried FPR values. Keep eight of RV64's 32 FPRs available for
// lowering and short-lived arithmetic results; final assembly remains the
// authoritative spill gate.
const MAX_GROUPED_MIR_FLOAT_LOCALS: usize = 24;
const MAX_NEW_POINTWISE_FLOAT_LIVE: usize = 5;
const JAM_FACTOR: i32 = 4;
const LAST_LANE_OFFSET: i32 = JAM_FACTOR - 1;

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
    BodyShape,
    LatchShape,
    ScalarShape,
    Domain,
    Induction,
    Dependence,
    Pressure,
}

impl Reject {
    const fn counter(self) -> &'static str {
        match self {
            Self::ControlShape => "rejected_control_shape",
            Self::NestShape => "rejected_nest_shape",
            Self::InitializerShape => "rejected_initializer_shape",
            Self::BodyShape => "rejected_body_shape",
            Self::LatchShape => "rejected_latch_shape",
            Self::ScalarShape => "rejected_scalar_shape",
            Self::Domain => "rejected_domain",
            Self::Induction => "rejected_induction",
            Self::Dependence => "rejected_dependence",
            Self::Pressure => "rejected_pressure",
        }
    }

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

#[derive(Clone)]
enum Candidate {
    Reduction(ReductionCandidate),
    Pointwise(PointwiseCandidate),
}

impl Candidate {
    const fn is_pointwise(&self) -> bool {
        matches!(self, Self::Pointwise(_))
    }
}

#[derive(Clone)]
struct ReductionCandidate {
    outer_preheader: BasicBlockId,
    outer_header: BasicBlockId,
    outer_condition: LocalId,
    inner_condition_statements: Vec<Statement>,
    inner_condition: LocalId,
    outer_induction: LocalId,
    bound: Operand,
    inner_initializers: Vec<Statement>,
    accumulator: LocalId,
    product: LocalId,
    common_operand: Operand,
    lane_operand: Operand,
    common_is_lhs: bool,
    lane_zero_accumulate: Vec<Statement>,
    inner_update: Vec<Statement>,
    output: Statement,
    outer_update_temp: LocalId,
}

#[derive(Clone)]
struct PointwiseCandidate {
    outer_preheader: BasicBlockId,
    outer_header: BasicBlockId,
    outer_condition: LocalId,
    inner_condition_statements: Vec<Statement>,
    inner_condition: LocalId,
    outer_induction: LocalId,
    bound: Operand,
    inner_initializers: Vec<Statement>,
    product: LocalId,
    common_seed: Place,
    output_seed: Place,
    lane_operand: Operand,
    common_is_lhs: bool,
    address: LocalId,
    result_statement: Statement,
    store_statement: Statement,
    inner_update: Vec<Statement>,
    outer_update_temp: LocalId,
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
        match match_candidate(
            function, analyses, outer_id, *inner_id, outer_loop, inner_loop,
        ) {
            Ok(candidate) => {
                let pointwise = candidate.is_pointwise();
                apply_candidate(function, candidate)?;
                counters.inc("rewrites");
                if pointwise {
                    counters.inc("pointwise_rewrites");
                }
                // The snapshot describes the pre-rewrite CFG. Stop after one
                // nest in this function so no later candidate consumes stale
                // loop, dominance, or SCEV facts.
                return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
            }
            Err(reject) => {
                counters.inc(reject.counter());
                if reject.is_shape() {
                    counters.inc("rejected_shape");
                }
            }
        }
    }

    Ok(ChangeSet::none())
}

fn match_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    outer_id: usize,
    inner_id: usize,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Result<Candidate, Reject> {
    if looks_like_pointwise_kernel(function, analyses, outer_loop, inner_loop) {
        return match_pointwise_candidate(
            function, analyses, outer_id, inner_id, outer_loop, inner_loop,
        )
        .map(Candidate::Pointwise);
    }
    match_reduction_candidate(function, analyses, outer_loop, inner_loop).map(Candidate::Reduction)
}

fn match_reduction_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Result<ReductionCandidate, Reject> {
    let cfg = analyses.cfg();
    let outer_preheader =
        unique_goto_preheader(function, cfg, outer_loop).ok_or(Reject::ControlShape)?;
    let inner_preheader =
        unique_goto_preheader(function, cfg, inner_loop).ok_or(Reject::ControlShape)?;

    let outer_guard = match_loop_guard(function, outer_loop.header).ok_or(Reject::ControlShape)?;
    let inner_guard = match_loop_guard(function, inner_loop.header).ok_or(Reject::ControlShape)?;

    if outer_guard.body != inner_preheader
        || inner_guard.exit != outer_loop.latch
        || inner_loop.latch != inner_guard.body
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
        inner_loop.latch,
        outer_loop.latch,
    ]);
    let expected_inner = HashSet::from([inner_loop.header, inner_loop.latch]);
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
    let body = match_inner_body(
        function,
        inner_loop.latch,
        inner_guard.induction,
        accumulator,
    )
    .ok_or(Reject::BodyShape)?;
    let latch = match_outer_latch(
        function,
        outer_loop.latch,
        outer_guard.induction,
        accumulator,
    )
    .ok_or(Reject::LatchShape)?;

    // Splitting adjacent columns creates lane-private scalar state. The grouped
    // path leaves the original locals holding lane zero, whereas scalar
    // execution would leave them holding the last lane. Reject the transform
    // when any such final value is observable after the outer loop.
    if lane_private_value_is_read_after_loop(
        function,
        cfg,
        outer_guard.exit,
        &outer_blocks,
        &[accumulator, body.product, body.accumulate_temp],
    ) {
        return Err(Reject::ScalarShape);
    }

    let inner_condition_statements = function
        .blocks
        .get(inner_loop.header)
        .map(|block| block.statements.clone())
        .ok_or(Reject::ControlShape)?;

    let matrix = match_matrix_pattern(
        analyses.alias(),
        &defined,
        outer_guard.induction,
        inner_guard.induction,
        &body.product_lhs,
        &body.product_rhs,
        &latch.output,
    )?;

    let distinct = HashSet::from([
        outer_guard.induction,
        inner_guard.induction,
        accumulator,
        body.product,
        body.accumulate_temp,
        body.inner_update_temp,
        latch.outer_update_temp,
        outer_guard.condition,
        inner_guard.condition,
    ]);
    if distinct.len() != 9
        || !distinct
            .iter()
            .all(|local| local_is_plain_i32(function, *local))
    {
        return Err(Reject::ScalarShape);
    }

    let original_peak = peak_integer_pressure(function, cfg, &outer_blocks);
    // The exact matcher fixes the rewrite's live-state growth, so this static
    // upper bound rejects nests that have consumed the backend reserve before
    // adding three accumulator lanes and their adjacent indices.
    if original_peak.saturating_add(MAX_NEW_GROUPED_INTEGER_LIVE) > MAX_GROUPED_MIR_INTEGER_PRESSURE
    {
        return Err(Reject::Pressure);
    }

    Ok(ReductionCandidate {
        outer_preheader,
        outer_header: outer_loop.header,
        outer_condition: outer_guard.condition,
        inner_condition_statements,
        inner_condition: inner_guard.condition,
        outer_induction: outer_guard.induction,
        bound: outer_guard.bound,
        inner_initializers,
        accumulator,
        product: body.product,
        common_operand: matrix.common,
        lane_operand: matrix.lane,
        common_is_lhs: matrix.common_is_lhs,
        lane_zero_accumulate: body.lane_zero_accumulate,
        inner_update: body.inner_update,
        output: latch.output,
        outer_update_temp: latch.outer_update_temp,
    })
}

fn looks_like_pointwise_kernel(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> bool {
    let cfg = analyses.cfg();
    let Some(inner_preheader) = unique_goto_preheader(function, cfg, inner_loop) else {
        return false;
    };
    let Some(inner_guard) = match_loop_guard(function, inner_loop.header) else {
        return false;
    };
    let initializer_matches = function.blocks.get(inner_preheader).is_some_and(|block| {
        matches!(block.statements.as_slice(), [statement]
                if assigned_i32_const(statement) == Some((inner_guard.induction, 0)))
    });
    if !initializer_matches || !outer_loop.blocks.contains(&inner_preheader) {
        return false;
    }
    function.blocks.get(inner_loop.latch).is_some_and(|block| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::Mul,
                        ty: ScalarType::F32,
                        ..
                    },
                    ..
                }
            )
        }) && block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Store {
                    ty: ScalarType::F32,
                    ..
                }
            )
        })
    })
}

#[derive(Clone)]
struct PointwiseBody {
    product: LocalId,
    product_lhs: Operand,
    product_rhs: Operand,
    address: LocalId,
    address_statement: Statement,
    result: LocalId,
    result_statement: Statement,
    store_statement: Statement,
    inner_update_temp: LocalId,
    inner_update: Vec<Statement>,
}

#[allow(clippy::too_many_arguments)]
fn match_pointwise_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    outer_id: usize,
    inner_id: usize,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Result<PointwiseCandidate, Reject> {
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

    let outer_preheader =
        unique_goto_preheader(function, cfg, outer_loop).ok_or(Reject::ControlShape)?;
    let inner_preheader =
        unique_goto_preheader(function, cfg, inner_loop).ok_or(Reject::ControlShape)?;
    let parent_preheader =
        unique_goto_preheader(function, cfg, parent_loop).ok_or(Reject::ControlShape)?;
    let outer_guard = match_loop_guard(function, outer_loop.header).ok_or(Reject::ControlShape)?;
    let inner_guard = match_loop_guard(function, inner_loop.header).ok_or(Reject::ControlShape)?;
    let parent_guard =
        match_loop_guard(function, parent_loop.header).ok_or(Reject::ControlShape)?;

    if outer_guard.body != inner_preheader
        || inner_guard.exit != outer_loop.latch
        || inner_loop.latch != inner_guard.body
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
        inner_loop.latch,
        outer_loop.latch,
    ]);
    let expected_inner = HashSet::from([inner_loop.header, inner_loop.latch]);
    if outer_blocks != expected_outer || inner_blocks != expected_inner {
        return Err(Reject::NestShape);
    }

    if outer_guard.bound != inner_guard.bound || outer_guard.bound != parent_guard.bound {
        return Err(Reject::Domain);
    }
    let defined = defined_locals(function, &outer_blocks);
    if !operand_is_loop_invariant(&outer_guard.bound, &defined) {
        return Err(Reject::Domain);
    }

    let source_row = successor_start_source(function, outer_preheader, outer_guard.induction)
        .ok_or(Reject::InitializerShape)?;
    if parent_guard.induction != source_row || defined.contains(&source_row) {
        return Err(Reject::Domain);
    }
    require_unit_induction(
        analyses.scev(),
        parent_loop,
        source_row,
        parent_preheader,
        function,
    )?;
    require_unit_step_induction(analyses.scev(), outer_loop, outer_guard.induction)?;
    require_unit_induction(
        analyses.scev(),
        inner_loop,
        inner_guard.induction,
        inner_preheader,
        function,
    )?;

    let inner_initializers =
        match_pointwise_inner_initializers(function, inner_preheader, inner_guard.induction)
            .ok_or(Reject::InitializerShape)?;
    let body = match_pointwise_body(function, inner_loop.latch, inner_guard.induction)
        .ok_or(Reject::BodyShape)?;
    let outer_update_temp =
        match_pointwise_outer_latch(function, outer_loop.latch, outer_guard.induction)
            .ok_or(Reject::LatchShape)?;

    if lane_private_value_is_read_after_loop(
        function,
        cfg,
        outer_guard.exit,
        &outer_blocks,
        &[body.product, body.result, body.address],
    ) {
        return Err(Reject::ScalarShape);
    }

    let pointwise = match_pointwise_matrix_pattern(
        analyses.alias(),
        source_row,
        outer_guard.induction,
        inner_guard.induction,
        &body.product_lhs,
        &body.product_rhs,
        &body.address_statement,
    )?;

    let distinct = HashSet::from([
        source_row,
        outer_guard.induction,
        inner_guard.induction,
        outer_guard.condition,
        inner_guard.condition,
        body.inner_update_temp,
        outer_update_temp,
    ]);
    if distinct.len() != 7
        || !distinct
            .iter()
            .all(|local| local_is_plain_i32(function, *local))
        || !local_is_plain_f32(function, body.product)
        || !local_is_plain_f32(function, body.result)
        || !local_is_pointer(function, body.address)
        || body.product == body.result
    {
        return Err(Reject::ScalarShape);
    }

    let original_integer_peak = peak_integer_pressure(function, cfg, &outer_blocks);
    let original_float_locals = float_locals_in_blocks(function, &outer_blocks);
    if original_integer_peak.saturating_add(MAX_NEW_POINTWISE_INTEGER_LIVE)
        > MAX_GROUPED_MIR_INTEGER_PRESSURE
        || original_float_locals.saturating_add(MAX_NEW_POINTWISE_FLOAT_LIVE)
            > MAX_GROUPED_MIR_FLOAT_LOCALS
    {
        return Err(Reject::Pressure);
    }

    let inner_condition_statements = function
        .blocks
        .get(inner_loop.header)
        .map(|block| block.statements.clone())
        .ok_or(Reject::ControlShape)?;

    Ok(PointwiseCandidate {
        outer_preheader,
        outer_header: outer_loop.header,
        outer_condition: outer_guard.condition,
        inner_condition_statements,
        inner_condition: inner_guard.condition,
        outer_induction: outer_guard.induction,
        bound: outer_guard.bound,
        inner_initializers,
        product: body.product,
        common_seed: pointwise.common_seed,
        output_seed: pointwise.output_seed,
        lane_operand: pointwise.lane,
        common_is_lhs: pointwise.common_is_lhs,
        address: body.address,
        result_statement: body.result_statement,
        store_statement: body.store_statement,
        inner_update: body.inner_update,
        outer_update_temp,
    })
}

fn match_pointwise_inner_initializers(
    function: &MirFunction,
    preheader: BasicBlockId,
    induction: LocalId,
) -> Option<Vec<Statement>> {
    let block = function.blocks.get(preheader)?;
    let [induction_init] = block.statements.as_slice() else {
        return None;
    };
    if assigned_i32_const(induction_init) != Some((induction, 0))
        || !matches!(block.terminator, Terminator::Goto(_))
    {
        return None;
    }
    Some(vec![induction_init.clone()])
}

fn match_pointwise_body(
    function: &MirFunction,
    body: BasicBlockId,
    induction: LocalId,
) -> Option<PointwiseBody> {
    let block = function.blocks.get(body)?;
    let [
        product_statement,
        address_statement,
        result_statement,
        store_statement,
        update_statement,
        copy_statement,
    ] = block.statements.as_slice()
    else {
        return None;
    };

    let Statement::Assign {
        place: Place::Local(product),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs: product_lhs,
                rhs: product_rhs,
                ty: ScalarType::F32,
            },
    } = product_statement
    else {
        return None;
    };
    let Statement::Assign {
        place: Place::Local(address),
        rvalue: Rvalue::AddressOf(_),
    } = address_statement
    else {
        return None;
    };
    let Statement::Assign {
        place: Place::Local(result),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Sub,
                lhs,
                rhs,
                ty: ScalarType::F32,
            },
    } = result_statement
    else {
        return None;
    };
    if !matches!(lhs, Operand::Copy(place) if place.as_ref() == &Place::Deref(*address))
        || copied_local(rhs) != Some(*product)
    {
        return None;
    }
    let Statement::Store {
        address: store_address,
        value,
        ty: ScalarType::F32,
    } = store_statement
    else {
        return None;
    };
    if copied_local(store_address) != Some(*address) || copied_local(value) != Some(*result) {
        return None;
    }
    let (inner_update_temp, update_base, update_amount) = assigned_add_const(update_statement)?;
    if update_base != induction
        || update_amount != 1
        || assigned_copy(copy_statement) != Some((induction, inner_update_temp))
        || !matches!(block.terminator, Terminator::Goto(_))
    {
        return None;
    }

    Some(PointwiseBody {
        product: *product,
        product_lhs: product_lhs.clone(),
        product_rhs: product_rhs.clone(),
        address: *address,
        address_statement: address_statement.clone(),
        result: *result,
        result_statement: result_statement.clone(),
        store_statement: store_statement.clone(),
        inner_update_temp,
        inner_update: vec![update_statement.clone(), copy_statement.clone()],
    })
}

fn match_pointwise_outer_latch(
    function: &MirFunction,
    latch: BasicBlockId,
    induction: LocalId,
) -> Option<LocalId> {
    let block = function.blocks.get(latch)?;
    let [update, copy] = block.statements.as_slice() else {
        return None;
    };
    let (outer_update_temp, update_base, update_amount) = assigned_add_const(update)?;
    (update_base == induction
        && update_amount == 1
        && assigned_copy(copy) == Some((induction, outer_update_temp)))
    .then_some(outer_update_temp)
}

#[derive(Clone)]
struct LoopGuard {
    induction: LocalId,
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
    let Statement::Assign {
        place: Place::Local(comparison_result),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = comparison
    else {
        return None;
    };
    let induction = copied_local(lhs)?;
    if !matches!(rhs, Operand::Const(ConstValue::I32(_)) | Operand::Copy(_)) {
        return None;
    }
    let condition = match tail {
        [] => *comparison_result,
        [
            Statement::Assign {
                place: Place::Local(condition),
                rvalue: Rvalue::Use(source),
            },
        ] if copied_local(source) == Some(*comparison_result) => *condition,
        [
            Statement::Assign {
                place: Place::Local(condition),
                rvalue:
                    Rvalue::Binary {
                        op: MirBinaryOp::Ne,
                        lhs,
                        rhs,
                        ty: ScalarType::I32,
                    },
            },
        ] if (copied_local(lhs) == Some(*comparison_result) && i32_constant(rhs) == Some(0))
            || (copied_local(rhs) == Some(*comparison_result) && i32_constant(lhs) == Some(0)) =>
        {
            *condition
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
    if copied_local(discr) != Some(condition) {
        return None;
    }
    Some(LoopGuard {
        induction,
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
    let Some(add_rec) = scev.add_rec(natural_loop.header, induction) else {
        return Err(Reject::Induction);
    };
    if add_rec.latch != natural_loop.latch
        || add_rec.step != 1
        || add_rec.start != ScevValue::ConstI32(0)
        || !latest_local_definition_is_zero(function, preheader, induction)
    {
        return Err(Reject::Induction);
    }
    Ok(())
}

fn require_unit_step_induction(
    scev: &ScevAnalysis,
    natural_loop: &NaturalLoop,
    induction: LocalId,
) -> Result<(), Reject> {
    let Some(add_rec) = scev.add_rec(natural_loop.header, induction) else {
        return Err(Reject::Induction);
    };
    if add_rec.latch != natural_loop.latch || add_rec.step != 1 {
        return Err(Reject::Induction);
    }
    Ok(())
}

fn successor_start_source(
    function: &MirFunction,
    preheader: BasicBlockId,
    induction: LocalId,
) -> Option<LocalId> {
    let statements = &function.blocks.get(preheader)?.statements;
    let (source, defining_index) =
        resolve_successor_start(statements, induction, statements.len(), 0)?;
    if source == induction
        || statements[defining_index + 1..]
            .iter()
            .any(|statement| statement_assigns_local(statement, source))
    {
        return None;
    }
    Some(source)
}

fn resolve_successor_start(
    statements: &[Statement],
    local: LocalId,
    before: usize,
    depth: usize,
) -> Option<(LocalId, usize)> {
    if depth > 4 {
        return None;
    }
    let (index, rvalue) =
        statements[..before]
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, statement)| {
                let Statement::Assign {
                    place: Place::Local(destination),
                    rvalue,
                } = statement
                else {
                    return None;
                };
                (*destination == local).then_some((index, rvalue))
            })?;
    match rvalue {
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => {
            if i32_constant(rhs) == Some(1) {
                return copied_local(lhs).map(|source| (source, index));
            }
            if i32_constant(lhs) == Some(1) {
                return copied_local(rhs).map(|source| (source, index));
            }
            None
        }
        Rvalue::Use(source) => {
            resolve_successor_start(statements, copied_local(source)?, index, depth + 1)
        }
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn statement_assigns_local(statement: &Statement, local: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(destination),
            ..
        } | Statement::ZeroInit {
            place: Place::Local(destination),
            ..
        } if *destination == local
    )
}

fn latest_local_definition_is_zero(
    function: &MirFunction,
    block: BasicBlockId,
    local: LocalId,
) -> bool {
    let Some(block) = function.blocks.get(block) else {
        return false;
    };
    for statement in block.statements.iter().rev() {
        let Statement::Assign {
            place: Place::Local(destination),
            rvalue,
        } = statement
        else {
            continue;
        };
        if *destination == local {
            return matches!(rvalue, Rvalue::Use(Operand::Const(ConstValue::I32(0))));
        }
    }
    false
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

#[derive(Clone)]
struct InnerBody {
    product: LocalId,
    product_lhs: Operand,
    product_rhs: Operand,
    accumulate_temp: LocalId,
    inner_update_temp: LocalId,
    lane_zero_accumulate: Vec<Statement>,
    inner_update: Vec<Statement>,
}

fn match_inner_body(
    function: &MirFunction,
    body: BasicBlockId,
    induction: LocalId,
    accumulator: LocalId,
) -> Option<InnerBody> {
    let block = function.blocks.get(body)?;
    let [
        product_statement,
        add_statement,
        accumulate_statement,
        update_statement,
        copy_statement,
    ] = block.statements.as_slice()
    else {
        return None;
    };

    let Statement::Assign {
        place: Place::Local(product),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs: product_lhs,
                rhs: product_rhs,
                ty: ScalarType::I32,
            },
    } = product_statement
    else {
        return None;
    };
    if !matches!(product_lhs, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
        || !matches!(product_rhs, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
    {
        return None;
    }

    let Statement::Assign {
        place: Place::Local(accumulate_temp),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = add_statement
    else {
        return None;
    };
    if !operands_are_locals(lhs, rhs, accumulator, *product) {
        return None;
    }
    if assigned_copy(accumulate_statement) != Some((accumulator, *accumulate_temp)) {
        return None;
    }
    let (inner_update_temp, update_base, update_amount) = assigned_add_const(update_statement)?;
    if update_base != induction
        || update_amount != 1
        || assigned_copy(copy_statement) != Some((induction, inner_update_temp))
        || !matches!(block.terminator, Terminator::Goto(_))
    {
        return None;
    }

    Some(InnerBody {
        product: *product,
        product_lhs: product_lhs.clone(),
        product_rhs: product_rhs.clone(),
        accumulate_temp: *accumulate_temp,
        inner_update_temp,
        lane_zero_accumulate: vec![add_statement.clone(), accumulate_statement.clone()],
        inner_update: vec![update_statement.clone(), copy_statement.clone()],
    })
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
    let (outer_update_temp, update_base, update_amount) = assigned_add_const(update)?;
    if update_base != induction
        || update_amount != 1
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

#[derive(Clone)]
struct MatrixPattern {
    common: Operand,
    lane: Operand,
    common_is_lhs: bool,
}

#[derive(Clone)]
struct PointwisePattern {
    common_seed: Place,
    output_seed: Place,
    lane: Operand,
    common_is_lhs: bool,
}

#[allow(clippy::too_many_arguments)]
fn match_pointwise_matrix_pattern(
    alias: &AliasFacts,
    source_row: LocalId,
    outer_induction: LocalId,
    inner_induction: LocalId,
    product_lhs: &Operand,
    product_rhs: &Operand,
    address_statement: &Statement,
) -> Result<PointwisePattern, Reject> {
    let Statement::Assign {
        rvalue: Rvalue::AddressOf(output),
        ..
    } = address_statement
    else {
        return Err(Reject::BodyShape);
    };
    let output = f32_matrix_access_from_place(output).ok_or(Reject::BodyShape)?;
    let lhs = f32_matrix_access_from_operand(product_lhs).ok_or(Reject::BodyShape)?;
    let rhs = f32_matrix_access_from_operand(product_rhs).ok_or(Reject::BodyShape)?;

    let (common, lane, common_is_lhs) = if pointwise_roles_match(
        &output,
        &lhs,
        &rhs,
        source_row,
        outer_induction,
        inner_induction,
    ) {
        (lhs, rhs, true)
    } else if pointwise_roles_match(
        &output,
        &rhs,
        &lhs,
        source_row,
        outer_induction,
        inner_induction,
    ) {
        (rhs, lhs, false)
    } else {
        return Err(Reject::Dependence);
    };

    let output_base = alias.place_base(&output.root);
    let common_base = alias.place_base(&common.root);
    let lane_base = alias.place_base(&lane.root);
    if !precise_base(output_base)
        || !precise_base(common_base)
        || !precise_base(lane_base)
        || output_base != common_base
        || output.root != common.root
        || lane_base == output_base
    {
        return Err(Reject::Dependence);
    }

    // `j` enters at exactly `i + 1` and advances monotonically, so every
    // grouped destination row `j + d` is strictly greater than the shared
    // source row `i`; the four destination rows are also pairwise distinct.
    // The factor comes from a different precise object. Consequently the
    // interleaving changes only read/read order and operations on disjoint
    // elements. Unknown provenance or a same-object factor fails closed.
    Ok(PointwisePattern {
        common_seed: Place::Index {
            base: Box::new(Place::Index {
                base: Box::new(common.root),
                index: common.row,
                stride: common.row_stride,
                element: ScalarType::F32,
            }),
            index: const_i32(0),
            stride: 1,
            element: ScalarType::F32,
        },
        output_seed: Place::Index {
            base: Box::new(Place::Index {
                base: Box::new(output.root),
                index: output.row,
                stride: output.row_stride,
                element: ScalarType::F32,
            }),
            index: const_i32(0),
            stride: 1,
            element: ScalarType::F32,
        },
        lane: if common_is_lhs {
            product_rhs.clone()
        } else {
            product_lhs.clone()
        },
        common_is_lhs,
    })
}

fn pointwise_roles_match(
    output: &MatrixAccess,
    common: &MatrixAccess,
    lane: &MatrixAccess,
    source_row: LocalId,
    outer_induction: LocalId,
    inner_induction: LocalId,
) -> bool {
    output.root == common.root
        && output.row_stride == common.row_stride
        && output.row_stride == lane.row_stride
        && copied_local(&output.row) == Some(outer_induction)
        && copied_local(&output.column) == Some(inner_induction)
        && copied_local(&common.row) == Some(source_row)
        && copied_local(&common.column) == Some(inner_induction)
        && copied_local(&lane.row) == Some(outer_induction)
        && copied_local(&lane.column) == Some(source_row)
}

#[allow(clippy::too_many_arguments)]
fn match_matrix_pattern(
    alias: &AliasFacts,
    defined: &HashSet<LocalId>,
    outer_induction: LocalId,
    inner_induction: LocalId,
    product_lhs: &Operand,
    product_rhs: &Operand,
    output_statement: &Statement,
) -> Result<MatrixPattern, Reject> {
    let Statement::Assign { place: output, .. } = output_statement else {
        return Err(Reject::LatchShape);
    };
    let output = matrix_access_from_place(output).ok_or(Reject::LatchShape)?;
    let lhs = matrix_access_from_operand(product_lhs).ok_or(Reject::BodyShape)?;
    let rhs = matrix_access_from_operand(product_rhs).ok_or(Reject::BodyShape)?;

    let (common, lane, common_is_lhs) = if matrix_roles_match(
        &output,
        &lhs,
        &rhs,
        defined,
        outer_induction,
        inner_induction,
    ) {
        (lhs, rhs, true)
    } else if matrix_roles_match(
        &output,
        &rhs,
        &lhs,
        defined,
        outer_induction,
        inner_induction,
    ) {
        (rhs, lhs, false)
    } else {
        return Err(Reject::Dependence);
    };

    let output_base = alias.place_base(&output.root);
    let lane_base = alias.place_base(&lane.root);
    let common_base = alias.place_base(&common.root);
    if !precise_base(output_base)
        || !precise_base(lane_base)
        || !precise_base(common_base)
        || output_base != lane_base
        || output.root != lane.root
        || common_base == output_base
    {
        return Err(Reject::Dependence);
    }

    // The only memory-order reversals are later-lane A[k][j+d] reads moving
    // before earlier-lane A[row][j+e] stores. Equality would require
    // `row_stride * (row - k) = d - e`, where 1 <= d - e <= 3. A row stride
    // greater than the largest lane distance makes every such integer equation
    // impossible. C is a different precise object, and all other cross-lane
    // pairs are read/read or retain their original order.
    if output.row_stride <= LAST_LANE_OFFSET as usize {
        return Err(Reject::Dependence);
    }

    Ok(MatrixPattern {
        common: if common_is_lhs {
            product_lhs.clone()
        } else {
            product_rhs.clone()
        },
        lane: if common_is_lhs {
            product_rhs.clone()
        } else {
            product_lhs.clone()
        },
        common_is_lhs,
    })
}

fn matrix_roles_match(
    output: &MatrixAccess,
    common: &MatrixAccess,
    lane: &MatrixAccess,
    defined: &HashSet<LocalId>,
    outer_induction: LocalId,
    inner_induction: LocalId,
) -> bool {
    output.root == lane.root
        && output.row_stride == lane.row_stride
        && output.row_stride == common.row_stride
        && copied_local(&output.column) == Some(outer_induction)
        && copied_local(&lane.column) == Some(outer_induction)
        && copied_local(&lane.row) == Some(inner_induction)
        && copied_local(&common.column) == Some(inner_induction)
        && common.row == output.row
        && operand_is_loop_invariant(&output.row, defined)
}

fn matrix_access_from_operand(operand: &Operand) -> Option<MatrixAccess> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    matrix_access_from_place(place)
}

fn f32_matrix_access_from_operand(operand: &Operand) -> Option<MatrixAccess> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    f32_matrix_access_from_place(place)
}

fn f32_matrix_access_from_place(place: &Place) -> Option<MatrixAccess> {
    let Place::Index {
        base,
        index: column,
        stride: 1,
        element: ScalarType::F32,
    } = place
    else {
        return None;
    };
    let Place::Index {
        base: root,
        index: row,
        stride: row_stride,
        element: ScalarType::F32,
    } = base.as_ref()
    else {
        return None;
    };
    if *row_stride == 0
        || !matches!(
            root.as_ref(),
            Place::Local(_) | Place::Global(_) | Place::Deref(_)
        )
        || !simple_i32_index(row)
        || !simple_i32_index(column)
    {
        return None;
    }
    Some(MatrixAccess {
        root: root.as_ref().clone(),
        row: row.clone(),
        column: column.clone(),
        row_stride: *row_stride,
    })
}

fn matrix_access_from_place(place: &Place) -> Option<MatrixAccess> {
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
    if !matches!(root.as_ref(), Place::Local(_) | Place::Global(_))
        || !simple_i32_index(row)
        || !simple_i32_index(column)
    {
        return None;
    }
    Some(MatrixAccess {
        root: root.as_ref().clone(),
        row: row.clone(),
        column: column.clone(),
        row_stride: *row_stride,
    })
}

fn simple_i32_index(operand: &Operand) -> bool {
    matches!(operand, Operand::Const(ConstValue::I32(_))) || copied_local(operand).is_some()
}

fn precise_base(base: MemoryBase) -> bool {
    matches!(base, MemoryBase::Local(_) | MemoryBase::Global(_))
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

fn local_is_plain_i32(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.ty == MirType::I32 && decl.object.is_none())
}

fn local_is_plain_f32(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.ty == MirType::F32 && decl.object.is_none())
}

fn local_is_pointer(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| matches!(decl.ty, MirType::Pointer { .. }) && decl.object.is_none())
}

fn float_locals_in_blocks(function: &MirFunction, blocks: &HashSet<BasicBlockId>) -> usize {
    let mut locals = HashSet::new();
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
                locals.insert(*local);
            }
            visit_statement_use_locals(statement, &mut |local| {
                locals.insert(local);
            });
        }
        visit_terminator_use_locals(&block.terminator, &mut |local| {
            locals.insert(local);
        });
    }
    locals
        .into_iter()
        .filter(|local| local_is_plain_f32(function, *local))
        .count()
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

fn copied_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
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
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    if let (Some(base), Some(amount)) = (copied_local(lhs), i32_constant(rhs)) {
        return Some((*destination, base, amount));
    }
    let (Some(base), Some(amount)) = (copied_local(rhs), i32_constant(lhs)) else {
        return None;
    };
    Some((*destination, base, amount))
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

fn push_i32_temp(function: &mut MirFunction) -> LocalId {
    function.locals.push(LocalDecl {
        name: None,
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}

fn push_f32_temp(function: &mut MirFunction) -> LocalId {
    function.locals.push(LocalDecl {
        name: None,
        ty: MirType::F32,
        object: None,
        kind: LocalKind::Temp,
    })
}

fn push_f32_pointer_temp(function: &mut MirFunction) -> LocalId {
    function.locals.push(LocalDecl {
        name: None,
        ty: MirType::Pointer {
            pointee: ScalarType::F32,
        },
        object: None,
        kind: LocalKind::Temp,
    })
}

fn build_pointwise_jammed_inner_body<const LANES: usize>(
    candidate: &PointwiseCandidate,
    shared_value: LocalId,
    common_cursor: LocalId,
    lane_indices: &[LocalId; LANES],
    lane_factors: &[LocalId; LANES],
    lane_addresses: &[LocalId; LANES],
) -> Vec<Statement> {
    let shared_operand = copy_local(shared_value);
    let mut statements = vec![Statement::Assign {
        place: Place::Local(shared_value),
        rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Deref(common_cursor)))),
    }];
    for ((lane_index, lane_factor), lane_address) in
        lane_indices.iter().zip(lane_factors).zip(lane_addresses)
    {
        let mut lane_map = LocalMap::default();
        lane_map.insert(candidate.outer_induction, *lane_index);
        lane_map.insert(candidate.address, *lane_address);
        let lane_operand = copy_local(*lane_factor);
        statements.push(Statement::Assign {
            place: Place::Local(candidate.product),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs: if candidate.common_is_lhs {
                    shared_operand.clone()
                } else {
                    lane_operand.clone()
                },
                rhs: if candidate.common_is_lhs {
                    lane_operand
                } else {
                    shared_operand.clone()
                },
                ty: ScalarType::F32,
            },
        });
        statements.push(remap_statement(&candidate.result_statement, &lane_map));
        statements.push(remap_statement(&candidate.store_statement, &lane_map));
        statements.push(Statement::Assign {
            place: Place::Local(*lane_address),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Deref(*lane_address)),
                index: const_i32(1),
                stride: 1,
                element: ScalarType::F32,
            }),
        });
    }
    statements.push(Statement::Assign {
        place: Place::Local(common_cursor),
        rvalue: Rvalue::AddressOf(Place::Index {
            base: Box::new(Place::Deref(common_cursor)),
            index: const_i32(1),
            stride: 1,
            element: ScalarType::F32,
        }),
    });
    statements.extend(candidate.inner_update.clone());
    statements
}

fn build_pointwise_factor_materializations<const LANES: usize>(
    candidate: &PointwiseCandidate,
    lane_indices: &[LocalId; LANES],
    lane_factors: &[LocalId; LANES],
) -> Vec<Statement> {
    lane_indices
        .iter()
        .zip(lane_factors)
        .map(|(lane_index, lane_factor)| {
            let mut lane_map = LocalMap::default();
            lane_map.insert(candidate.outer_induction, *lane_index);
            Statement::Assign {
                place: Place::Local(*lane_factor),
                rvalue: Rvalue::Use(remap_operand(&candidate.lane_operand, &lane_map)),
            }
        })
        .collect()
}

fn build_pointwise_address_initializers<const LANES: usize>(
    candidate: &PointwiseCandidate,
    lane_indices: &[LocalId; LANES],
    lane_addresses: &[LocalId; LANES],
) -> Vec<Statement> {
    let seed = Statement::Assign {
        place: Place::Local(candidate.address),
        rvalue: Rvalue::AddressOf(candidate.output_seed.clone()),
    };
    lane_indices
        .iter()
        .zip(lane_addresses)
        .map(|(lane_index, lane_address)| {
            let mut lane_map = LocalMap::default();
            lane_map.insert(candidate.outer_induction, *lane_index);
            lane_map.insert(candidate.address, *lane_address);
            remap_statement(&seed, &lane_map)
        })
        .collect()
}

fn build_jammed_inner_body(
    candidate: &ReductionCandidate,
    shared_value: LocalId,
    lane_operands: Vec<Operand>,
    lane_accumulate_sequences: Vec<Vec<Statement>>,
) -> Vec<Statement> {
    let shared_operand = copy_local(shared_value);
    let mut statements = vec![Statement::Assign {
        place: Place::Local(shared_value),
        rvalue: Rvalue::Use(candidate.common_operand.clone()),
    }];
    for (lane_operand, accumulate_sequence) in
        lane_operands.into_iter().zip(lane_accumulate_sequences)
    {
        // Product and add-result locals are dead before the next lane starts,
        // so reusing them avoids two new virtual registers per extra lane.
        statements.push(Statement::Assign {
            place: Place::Local(candidate.product),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs: if candidate.common_is_lhs {
                    shared_operand.clone()
                } else {
                    lane_operand.clone()
                },
                rhs: if candidate.common_is_lhs {
                    lane_operand
                } else {
                    shared_operand.clone()
                },
                ty: ScalarType::I32,
            },
        });
        statements.extend(accumulate_sequence);
    }
    statements.extend(candidate.inner_update.clone());
    statements
}

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
    match candidate {
        Candidate::Reduction(candidate) => apply_reduction_candidate(function, candidate),
        Candidate::Pointwise(candidate) => apply_pointwise_candidate(function, candidate),
    }
}

fn apply_reduction_candidate(
    function: &mut MirFunction,
    candidate: ReductionCandidate,
) -> Result<(), CompileError> {
    let preheader_is_current = function
        .blocks
        .get(candidate.outer_preheader)
        .is_some_and(|block| block.terminator == Terminator::Goto(candidate.outer_header));
    if !preheader_is_current {
        return Err(CompileError::new(
            "internal error: unroll-and-jam preheader changed before rewrite",
        ));
    }

    let lane_one_index = push_i32_temp(function);
    let lane_two_index = push_i32_temp(function);
    let lane_three_index = push_i32_temp(function);
    let lane_one_accumulator = push_i32_temp(function);
    let lane_two_accumulator = push_i32_temp(function);
    let lane_three_accumulator = push_i32_temp(function);
    let shared_value = push_i32_temp(function);
    // The factor-two cleanup needs its own single-definition index. Reusing
    // lane_one_index would make the later cursor coalescer reject both paths.
    let cleanup_lane_one_index = push_i32_temp(function);

    let base = function.blocks.next_id().raw();
    let block_id = |offset: u32| {
        base.checked_add(offset)
            .map(BasicBlockId::from_raw)
            .ok_or_else(|| CompileError::new("too many MIR blocks for unroll-and-jam"))
    };
    let group_header = block_id(0)?;
    let group_preheader = block_id(1)?;
    let group_inner_header = block_id(2)?;
    let group_body = block_id(3)?;
    let group_latch = block_id(4)?;
    let cleanup_header = block_id(5)?;
    let cleanup_preheader = block_id(6)?;
    let cleanup_inner_header = block_id(7)?;
    let cleanup_body = block_id(8)?;
    let cleanup_latch = block_id(9)?;

    let lane_indices = [
        candidate.outer_induction,
        lane_one_index,
        lane_two_index,
        lane_three_index,
    ];
    let lane_accumulators = [
        candidate.accumulator,
        lane_one_accumulator,
        lane_two_accumulator,
        lane_three_accumulator,
    ];

    let mut lane_operands = Vec::with_capacity(JAM_FACTOR as usize);
    let mut lane_accumulate_sequences = Vec::with_capacity(JAM_FACTOR as usize);
    let mut lane_outputs = Vec::with_capacity(JAM_FACTOR as usize);
    for (lane_index, lane_accumulator) in lane_indices.into_iter().zip(lane_accumulators) {
        let mut lane_map = LocalMap::default();
        lane_map.insert(candidate.outer_induction, lane_index);
        lane_map.insert(candidate.accumulator, lane_accumulator);
        lane_operands.push(remap_operand(&candidate.lane_operand, &lane_map));
        lane_accumulate_sequences.push(
            candidate
                .lane_zero_accumulate
                .iter()
                .map(|statement| remap_statement(statement, &lane_map))
                .collect::<Vec<_>>(),
        );
        lane_outputs.push(remap_statement(&candidate.output, &lane_map));
    }

    let grouped_body_statements = build_jammed_inner_body(
        &candidate,
        shared_value,
        lane_operands,
        lane_accumulate_sequences,
    );

    let mut cleanup_map = LocalMap::default();
    cleanup_map.insert(candidate.outer_induction, cleanup_lane_one_index);
    cleanup_map.insert(candidate.accumulator, lane_one_accumulator);
    let cleanup_lane_operands = vec![
        candidate.lane_operand.clone(),
        remap_operand(&candidate.lane_operand, &cleanup_map),
    ];
    let cleanup_accumulate_sequences = vec![
        candidate.lane_zero_accumulate.clone(),
        candidate
            .lane_zero_accumulate
            .iter()
            .map(|statement| remap_statement(statement, &cleanup_map))
            .collect(),
    ];
    let cleanup_body_statements = build_jammed_inner_body(
        &candidate,
        shared_value,
        cleanup_lane_operands,
        cleanup_accumulate_sequences,
    );
    let cleanup_lane_one_output = remap_statement(&candidate.output, &cleanup_map);

    let mut group_initializers = candidate.inner_initializers.clone();
    for accumulator in [
        lane_one_accumulator,
        lane_two_accumulator,
        lane_three_accumulator,
    ] {
        group_initializers.push(Statement::Assign {
            place: Place::Local(accumulator),
            rvalue: Rvalue::Use(const_i32(0)),
        });
    }

    // PERF: Four adjacent output columns share one C[row][k] load and one
    // inner branch while retaining four independent accumulator chains. For
    // many_mat_cal-2 at T=411 this removes another 17,229,942 common loads and
    // the same number of inner-loop control/update groups compared with the
    // old factor-two form. A factor-two cleanup handles two remaining columns;
    // the original step-one loop then handles the final 0..1 column without a
    // cloned epilogue.
    // The grouped induction starts at zero and advances by four. Its largest
    // reachable dispatch value is therefore at most i32::MAX - 3; a taken
    // `j + 3 < n` additionally proves the step-four update cannot overflow.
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
                place: Place::Local(lane_two_index),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_local(candidate.outer_induction),
                    rhs: const_i32(2),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(lane_three_index),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_local(candidate.outer_induction),
                    rhs: const_i32(LAST_LANE_OFFSET),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(candidate.outer_condition),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: copy_local(lane_three_index),
                    rhs: candidate.bound.clone(),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.outer_condition),
            false_target: cleanup_header,
            true_target: group_preheader,
        },
    });
    function.blocks.push(BasicBlock {
        statements: group_initializers,
        terminator: Terminator::Goto(group_inner_header),
    });
    function.blocks.push(BasicBlock {
        statements: candidate.inner_condition_statements.clone(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.inner_condition),
            false_target: group_latch,
            true_target: group_body,
        },
    });
    function.blocks.push(BasicBlock {
        statements: grouped_body_statements,
        terminator: Terminator::Goto(group_inner_header),
    });
    lane_outputs.push(Statement::Assign {
        place: Place::Local(candidate.outer_update_temp),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs: copy_local(candidate.outer_induction),
            rhs: const_i32(JAM_FACTOR),
            ty: ScalarType::I32,
        },
    });
    lane_outputs.push(Statement::Assign {
        place: Place::Local(candidate.outer_induction),
        rvalue: Rvalue::Use(copy_local(candidate.outer_update_temp)),
    });
    function.blocks.push(BasicBlock {
        statements: lane_outputs,
        terminator: Terminator::Goto(group_header),
    });
    function.blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(cleanup_lane_one_index),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_local(candidate.outer_induction),
                    rhs: const_i32(1),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(candidate.outer_condition),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: copy_local(cleanup_lane_one_index),
                    rhs: candidate.bound.clone(),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.outer_condition),
            false_target: candidate.outer_header,
            true_target: cleanup_preheader,
        },
    });
    let mut cleanup_initializers = candidate.inner_initializers.clone();
    cleanup_initializers.push(Statement::Assign {
        place: Place::Local(lane_one_accumulator),
        rvalue: Rvalue::Use(const_i32(0)),
    });
    function.blocks.push(BasicBlock {
        statements: cleanup_initializers,
        terminator: Terminator::Goto(cleanup_inner_header),
    });
    function.blocks.push(BasicBlock {
        statements: candidate.inner_condition_statements,
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.inner_condition),
            false_target: cleanup_latch,
            true_target: cleanup_body,
        },
    });
    function.blocks.push(BasicBlock {
        statements: cleanup_body_statements,
        terminator: Terminator::Goto(cleanup_inner_header),
    });
    function.blocks.push(BasicBlock {
        statements: vec![
            candidate.output,
            cleanup_lane_one_output,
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
        // The factor-four guard failed before entering this cleanup. After one
        // pair advances `j` by two, `j + 1` is the already-proved-false
        // `old_j + 3`, so this backedge can take the pair body at most once.
        terminator: Terminator::Goto(cleanup_header),
    });

    let Some(preheader) = function.blocks.get_mut(candidate.outer_preheader) else {
        return Err(CompileError::new(
            "internal error: missing unroll-and-jam preheader",
        ));
    };
    preheader.terminator = Terminator::Goto(group_header);

    Ok(())
}

fn apply_pointwise_candidate(
    function: &mut MirFunction,
    candidate: PointwiseCandidate,
) -> Result<(), CompileError> {
    let preheader_is_current = function
        .blocks
        .get(candidate.outer_preheader)
        .is_some_and(|block| block.terminator == Terminator::Goto(candidate.outer_header));
    if !preheader_is_current {
        return Err(CompileError::new(
            "internal error: pointwise unroll-and-jam preheader changed before rewrite",
        ));
    }

    let lane_one_index = push_i32_temp(function);
    let lane_two_index = push_i32_temp(function);
    let lane_three_index = push_i32_temp(function);
    let cleanup_lane_one_index = push_i32_temp(function);
    let shared_value = push_f32_temp(function);
    // PERF: A[j + lane][i] is invariant in k. Materializing the four factors
    // in the grouped preheader turns the hot factor-four body from nine loads
    // into the intended five (four destination loads plus one shared B[i][k]
    // load). The same four FPR temporaries are reused by the disjoint pair-tail
    // path, keeping the pressure bound checked by the matcher exact.
    let lane_zero_factor = push_f32_temp(function);
    let lane_one_factor = push_f32_temp(function);
    let lane_two_factor = push_f32_temp(function);
    let lane_three_factor = push_f32_temp(function);
    // PERF: The exact matrix proof permits four independent destination
    // cursors. Seed them outside k and advance each by four bytes after its
    // store, instead of rebuilding `base + row_offset + k * 4` in every lane
    // and iteration. Together with the shared-source cursor this costs five
    // pointer adds per four rows, versus eight in four scalar k loops.
    let lane_one_address = push_f32_pointer_temp(function);
    let lane_two_address = push_f32_pointer_temp(function);
    let lane_three_address = push_f32_pointer_temp(function);
    let common_cursor = push_f32_pointer_temp(function);

    let base = function.blocks.next_id().raw();
    let block_id = |offset: u32| {
        base.checked_add(offset)
            .map(BasicBlockId::from_raw)
            .ok_or_else(|| CompileError::new("too many MIR blocks for pointwise unroll-and-jam"))
    };
    let group_header = block_id(0)?;
    let group_lane_one_guard = block_id(1)?;
    let group_lane_two_guard = block_id(2)?;
    let group_lane_three_guard = block_id(3)?;
    let group_preheader = block_id(4)?;
    let group_inner_header = block_id(5)?;
    let group_body = block_id(6)?;
    let group_latch = block_id(7)?;
    let cleanup_header = block_id(8)?;
    let cleanup_lane_one_guard = block_id(9)?;
    let cleanup_preheader = block_id(10)?;
    let cleanup_inner_header = block_id(11)?;
    let cleanup_body = block_id(12)?;
    let cleanup_latch = block_id(13)?;

    let grouped_lane_indices = [
        candidate.outer_induction,
        lane_one_index,
        lane_two_index,
        lane_three_index,
    ];
    let grouped_lane_factors = [
        lane_zero_factor,
        lane_one_factor,
        lane_two_factor,
        lane_three_factor,
    ];
    let cleanup_lane_indices = [candidate.outer_induction, cleanup_lane_one_index];
    let cleanup_lane_factors = [lane_zero_factor, lane_one_factor];
    let grouped_lane_addresses = [
        candidate.address,
        lane_one_address,
        lane_two_address,
        lane_three_address,
    ];
    let cleanup_lane_addresses = [candidate.address, lane_one_address];
    let grouped_body_statements = build_pointwise_jammed_inner_body(
        &candidate,
        shared_value,
        common_cursor,
        &grouped_lane_indices,
        &grouped_lane_factors,
        &grouped_lane_addresses,
    );
    let cleanup_body_statements = build_pointwise_jammed_inner_body(
        &candidate,
        shared_value,
        common_cursor,
        &cleanup_lane_indices,
        &cleanup_lane_factors,
        &cleanup_lane_addresses,
    );
    let mut grouped_initializers = vec![Statement::Assign {
        place: Place::Local(common_cursor),
        rvalue: Rvalue::AddressOf(candidate.common_seed.clone()),
    }];
    grouped_initializers.extend(build_pointwise_factor_materializations(
        &candidate,
        &grouped_lane_indices,
        &grouped_lane_factors,
    ));
    grouped_initializers.extend(build_pointwise_address_initializers(
        &candidate,
        &grouped_lane_indices,
        &grouped_lane_addresses,
    ));
    grouped_initializers.extend(candidate.inner_initializers.clone());
    let mut cleanup_initializers = vec![Statement::Assign {
        place: Place::Local(common_cursor),
        rvalue: Rvalue::AddressOf(candidate.common_seed.clone()),
    }];
    cleanup_initializers.extend(build_pointwise_factor_materializations(
        &candidate,
        &cleanup_lane_indices,
        &cleanup_lane_factors,
    ));
    cleanup_initializers.extend(build_pointwise_address_initializers(
        &candidate,
        &cleanup_lane_indices,
        &cleanup_lane_addresses,
    ));
    cleanup_initializers.extend(candidate.inner_initializers.clone());

    // PERF: Four adjacent destination rows share one B[i][k] load and one hot
    // inner-loop branch. The extra staged row guards execute once per group,
    // outside the O(n) k loop, while avoiding three duplicate shared loads and
    // three inner control/update groups. Exact parent-IV and AA proofs above
    // establish that all four destination streams are disjoint from B[i][k].
    //
    // Each `lane + 1` is formed only on a path where `lane < bound`; because
    // `bound` is i32, that comparison proves `lane <= i32::MAX - 1`. The final
    // step-four/two updates are likewise dominated by successful checks for
    // lane three/one. This staged form is required for a non-zero `i + 1`
    // start: eagerly evaluating `j + 3` could overflow near i32::MAX.
    function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(candidate.outer_condition),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: copy_local(candidate.outer_induction),
                rhs: candidate.bound.clone(),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.outer_condition),
            false_target: candidate.outer_header,
            true_target: group_lane_one_guard,
        },
    });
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
                place: Place::Local(candidate.outer_condition),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: copy_local(lane_one_index),
                    rhs: candidate.bound.clone(),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.outer_condition),
            false_target: candidate.outer_header,
            true_target: group_lane_two_guard,
        },
    });
    function.blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(lane_two_index),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_local(lane_one_index),
                    rhs: const_i32(1),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(candidate.outer_condition),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: copy_local(lane_two_index),
                    rhs: candidate.bound.clone(),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.outer_condition),
            false_target: cleanup_header,
            true_target: group_lane_three_guard,
        },
    });
    function.blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(lane_three_index),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_local(lane_two_index),
                    rhs: const_i32(1),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(candidate.outer_condition),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: copy_local(lane_three_index),
                    rhs: candidate.bound.clone(),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.outer_condition),
            false_target: cleanup_header,
            true_target: group_preheader,
        },
    });
    function.blocks.push(BasicBlock {
        statements: grouped_initializers,
        terminator: Terminator::Goto(group_inner_header),
    });
    function.blocks.push(BasicBlock {
        statements: candidate.inner_condition_statements.clone(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.inner_condition),
            false_target: group_latch,
            true_target: group_body,
        },
    });
    function.blocks.push(BasicBlock {
        statements: grouped_body_statements,
        terminator: Terminator::Goto(group_inner_header),
    });
    function.blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(candidate.outer_update_temp),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_local(candidate.outer_induction),
                    rhs: const_i32(JAM_FACTOR),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(candidate.outer_induction),
                rvalue: Rvalue::Use(copy_local(candidate.outer_update_temp)),
            },
        ],
        terminator: Terminator::Goto(group_header),
    });
    function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(candidate.outer_condition),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: copy_local(candidate.outer_induction),
                rhs: candidate.bound.clone(),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.outer_condition),
            false_target: candidate.outer_header,
            true_target: cleanup_lane_one_guard,
        },
    });
    function.blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(cleanup_lane_one_index),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_local(candidate.outer_induction),
                    rhs: const_i32(1),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(candidate.outer_condition),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: copy_local(cleanup_lane_one_index),
                    rhs: candidate.bound.clone(),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.outer_condition),
            false_target: candidate.outer_header,
            true_target: cleanup_preheader,
        },
    });
    function.blocks.push(BasicBlock {
        statements: cleanup_initializers,
        terminator: Terminator::Goto(cleanup_inner_header),
    });
    function.blocks.push(BasicBlock {
        statements: candidate.inner_condition_statements,
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.inner_condition),
            false_target: cleanup_latch,
            true_target: cleanup_body,
        },
    });
    function.blocks.push(BasicBlock {
        statements: cleanup_body_statements,
        terminator: Terminator::Goto(cleanup_inner_header),
    });
    function.blocks.push(BasicBlock {
        statements: vec![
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
        terminator: Terminator::Goto(cleanup_header),
    });

    let Some(preheader) = function.blocks.get_mut(candidate.outer_preheader) else {
        return Err(CompileError::new(
            "internal error: missing pointwise unroll-and-jam preheader",
        ));
    };
    preheader.terminator = Terminator::Goto(group_header);

    Ok(())
}
