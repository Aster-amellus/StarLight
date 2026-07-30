use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::affine::{
    AffineConstraint, AffineExpr, AffineResolver, GroupedLaneAccesses,
};
use crate::mir::core::expr::{
    assign_i32_add_const, assign_i32_binary, assign_local, const_i32, copied_local, copy_local,
    local_is_plain_i32,
};
use crate::mir::core::lane_schedule::{GroupedLaneBody, GroupedLaneSchedule};
use crate::mir::core::liveness::{
    LOOP_INTEGER_PRESSURE_LIMIT, loop_integer_pressure_fits, peak_integer_pressure,
    peak_register_pressure,
};
use crate::mir::core::loop_shape::{
    CountedLoop, GROUPED_LANE_COUNT, GROUPED_LANE_STEP, GroupedLaneLocals, JammedLoopControl,
    analyze_perfect_counted_loop_nest, analyze_square_counted_loop_nest, clone_zero_initializers,
    find_multiply_add_reduction, match_accumulator_output_latch, unique_goto_preheader,
};
use crate::mir::core::remap::{remap_operand, remap_statement};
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
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType, Operand,
    Place, Rvalue, Statement, Terminator,
};

pub struct LoopUnrollAndJam;

// PERF: GreedyRA exposes 25 allocatable integer registers. Reserve five for
// address lowering, ABI-fixed shuffles, and values introduced after MIR. Four
// adjacent output lanes add three indices, three accumulators, and one shared
// load value; the original product/add temporaries are reused lane by lane.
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
    Reduction(GroupedLaneSchedule),
    Pointwise(PointwiseCandidate),
}

impl Candidate {
    const fn is_pointwise(&self) -> bool {
        matches!(self, Self::Pointwise(_))
    }
}

#[derive(Clone, Copy)]
struct CandidateRejections {
    reduction: Reject,
    pointwise: Reject,
}

#[derive(Clone)]
struct PointwiseCandidate {
    control: JammedLoopControl,
    common_seed: Place,
    common_operand: Operand,
    lane_operand: Operand,
    address: LocalId,
    lane_body: Vec<Statement>,
    inner_update: Vec<Statement>,
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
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
            outer_id,
            inner_id,
            outer_loop,
            inner_loop,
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

    Ok(ChangeSet::none())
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
) -> Result<GroupedLaneSchedule, Reject> {
    let cfg = analyses.cfg();
    let nest =
        analyze_square_counted_loop_nest(function, cfg, analyses.scev(), outer_loop, inner_loop)
            .ok_or(Reject::ControlShape)?;
    let outer_guard = nest.outer;
    let inner_guard = nest.inner;
    let inner_preheader = inner_guard.preheader;
    let outer_latch = outer_guard.latch;
    let inner_latch = inner_guard.latch;
    let outer_values = nest.outer_values;
    if inner_latch != inner_guard.body {
        return Err(Reject::ControlShape);
    }

    let outer_blocks = nest.outer_blocks;
    let inner_blocks = nest.inner_blocks;
    let defined = nest.outer_defs;
    let expected_outer = HashSet::from([
        outer_loop.header,
        inner_preheader,
        inner_loop.header,
        inner_latch,
        outer_latch,
    ]);
    let expected_inner = HashSet::from([inner_loop.header, inner_latch]);
    if outer_blocks != expected_outer || inner_blocks != expected_inner {
        return Err(Reject::NestShape);
    }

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
        .scalar_remainder_contract(
            [accumulator, body.product, body.accumulate_temp],
            outer_guard.exit,
        )
        .map_err(|_| Reject::ScalarShape)?;
    let Statement::Assign { place: output, .. } = &latch.output else {
        return Err(Reject::LatchShape);
    };
    let grouped = GroupedLaneAccesses::analyze(
        analyses.alias(),
        output,
        &[(&body.product_lhs, &body.product_rhs)],
        &defined,
        outer_guard.induction,
        &[outer_guard.induction, inner_guard.induction],
        GROUPED_LANE_STEP,
        ScalarType::I32,
        &[],
        &[],
    )
    .ok_or(Reject::Dependence)?;
    let [matrix] = grouped.roles.as_slice() else {
        return Err(Reject::Dependence);
    };

    let distinct = HashSet::from([
        outer_guard.induction,
        inner_guard.induction,
        accumulator,
        body.product,
        body.accumulate_temp,
        body.inner_update_temp,
        latch.update_temp,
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
    if !loop_integer_pressure_fits(original_peak, MAX_NEW_GROUPED_INTEGER_LIVE) {
        return Err(Reject::Pressure);
    }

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
        body: GroupedLaneBody::Linear(body.lane_body),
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

    let parent_preheader =
        unique_goto_preheader(function, cfg, parent_loop).ok_or(Reject::ControlShape)?;
    let counted =
        analyze_perfect_counted_loop_nest(function, cfg, analyses.scev(), outer_loop, inner_loop)
            .ok_or(Reject::ControlShape)?;
    let outer_guard = counted.outer;
    let inner_guard = counted.inner;
    let outer_preheader = outer_guard.preheader;
    let inner_preheader = inner_guard.preheader;
    let outer_latch = outer_guard.latch;
    let inner_latch = inner_guard.latch;
    let outer_values = counted.outer_values;
    let parent_guard = analyses
        .exact_forward_lt_loop(function, parent_loop)
        .ok_or(Reject::ControlShape)?;

    if inner_latch != inner_guard.body {
        return Err(Reject::ControlShape);
    }

    let outer_blocks = counted.outer_blocks;
    let inner_blocks = counted.inner_blocks;
    let defined = counted.outer_defs;
    let expected_outer = HashSet::from([
        outer_loop.header,
        inner_preheader,
        inner_loop.header,
        inner_latch,
        outer_latch,
    ]);
    let expected_inner = HashSet::from([inner_loop.header, inner_latch]);
    if outer_blocks != expected_outer || inner_blocks != expected_inner {
        return Err(Reject::NestShape);
    }

    if outer_guard.bound != inner_guard.bound || outer_guard.bound != parent_guard.bound {
        return Err(Reject::Domain);
    }
    let source_row =
        successor_start_source(function, analyses, outer_preheader, outer_guard.induction)
            .ok_or(Reject::InitializerShape)?;
    if parent_guard.induction != source_row || defined.contains(&source_row) {
        return Err(Reject::Domain);
    }
    require_zero_start_unit_induction(&parent_guard, parent_preheader)?;
    require_unit_step_induction(&outer_guard)?;
    require_zero_start_unit_induction(&inner_guard, inner_preheader)?;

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

    let boundary = outer_values
        .scalar_remainder_contract(body.private_locals.iter().copied(), outer_guard.exit)
        .map_err(|_| Reject::ScalarShape)?;

    let pointwise = analyze_grouped_update_accesses(
        analyses.alias(),
        &defined,
        source_row,
        outer_guard.induction,
        inner_guard.induction,
        &body.direct_inputs,
        &body.output,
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
        || !local_is_pointer(function, body.address)
    {
        return Err(Reject::ScalarShape);
    }

    let original_pressure = peak_register_pressure(function, cfg, &outer_blocks);
    if original_pressure
        .integer
        .saturating_add(MAX_NEW_POINTWISE_INTEGER_LIVE)
        > LOOP_INTEGER_PRESSURE_LIMIT
        || original_pressure
            .float
            .saturating_add(MAX_NEW_POINTWISE_FLOAT_LIVE)
            > MAX_GROUPED_MIR_FLOAT_LOCALS
    {
        return Err(Reject::Pressure);
    }

    Ok(PointwiseCandidate {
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
        address: body.address,
        lane_body: body.lane_body,
        inner_update: body.inner_update,
    })
}

fn match_pointwise_body(function: &MirFunction, counted: &CountedLoop) -> Option<PointwiseBody> {
    let block = function.blocks.get(counted.latch)?;
    let writeback_index = counted.induction_writeback_index(function)?;
    let work = block
        .statements
        .iter()
        .enumerate()
        .filter(|(index, _)| !counted.induction_update_statements.contains(index))
        .collect::<Vec<_>>();
    if counted.step != 1
        || work.iter().any(|(index, _)| *index >= writeback_index)
        || !matches!(block.terminator, Terminator::Goto(_))
    {
        return None;
    }

    let mut address = None;
    let mut output = None;
    let mut store_count = 0;
    let mut private_locals = Vec::new();
    for (_, statement) in &work {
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
            Statement::Store {
                ty: ScalarType::F32,
                ..
            } => store_count += 1,
            Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {
                return None;
            }
        }
    }
    let address = address?;
    let output = output?;
    if store_count != 1
        || !work
            .iter()
            .all(|(_, statement)| pointwise_statement_is_replayable(function, statement, address))
    {
        return None;
    }
    private_locals.sort_by_key(|local| local.raw());
    private_locals.dedup();

    let mut direct_inputs = Vec::new();
    for (_, statement) in &work {
        let mut statement = (*statement).clone();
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
        lane_body: work
            .iter()
            .map(|(_, statement)| (*statement).clone())
            .collect(),
        inner_update_temp: counted.induction_update_temp(function)?,
        inner_update: counted.clone_induction_update(function)?,
    })
}

fn pointwise_statement_is_replayable(
    function: &MirFunction,
    statement: &Statement,
    address: LocalId,
) -> bool {
    match statement {
        Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::AddressOf(_),
        } => *destination == address,
        Statement::Assign {
            place: Place::Local(destination),
            rvalue,
        } => {
            local_is_plain_f32(function, *destination)
                && match rvalue {
                    Rvalue::Use(operand) | Rvalue::Unary { arg: operand, .. } => {
                        pointwise_operand_is_replayable(operand, address)
                    }
                    Rvalue::Binary { lhs, rhs, ty, .. } => {
                        *ty == ScalarType::F32
                            && pointwise_operand_is_replayable(lhs, address)
                            && pointwise_operand_is_replayable(rhs, address)
                    }
                    Rvalue::Cast { arg, to, .. } => {
                        *to == ScalarType::F32 && pointwise_operand_is_replayable(arg, address)
                    }
                    Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
                }
        }
        Statement::Store {
            address: store_address,
            value,
            ty: ScalarType::F32,
        } => {
            copied_local(store_address) == Some(address)
                && matches!(value, Operand::Copy(place) if matches!(place.as_ref(), Place::Local(_)))
        }
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => false,
    }
}

fn pointwise_operand_is_replayable(operand: &Operand, address: LocalId) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(_) | Place::Index { .. } => true,
            Place::Deref(local) => *local == address,
            Place::Global(_) => false,
        },
        Operand::Move(_) => false,
    }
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

fn require_unit_step_induction(counted: &CountedLoop) -> Result<(), Reject> {
    if counted.step != 1 {
        return Err(Reject::Induction);
    }
    Ok(())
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
            } => Some(*local),
            Statement::Assign { .. } | Statement::ZeroInit { .. } | Statement::Store { .. } => None,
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
    product: LocalId,
    product_lhs: Operand,
    product_rhs: Operand,
    accumulate_temp: LocalId,
    inner_update_temp: LocalId,
    lane_body: Vec<Statement>,
    inner_update: Vec<Statement>,
}

fn match_inner_body(function: &MirFunction, counted: &CountedLoop) -> Option<InnerBody> {
    let block = function.blocks.get(counted.latch)?;
    let reduction = find_multiply_add_reduction(block)?;
    if counted.step != 1
        || counted.induction_update_statements.is_empty()
        || block.statements.iter().enumerate().any(|(index, _)| {
            !reduction.statement_indices.contains(&index)
                && !counted.induction_update_statements.contains(&index)
        })
        || !matches!(block.terminator, Terminator::Goto(_))
    {
        return None;
    }
    if !matches!(&reduction.product_lhs, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
        || !matches!(&reduction.product_rhs, Operand::Copy(place) if matches!(place.as_ref(), Place::Index { .. }))
    {
        return None;
    }
    let inner_update = counted.clone_induction_update(function)?;
    let Place::Local(inner_update_temp) = statement_def_place(inner_update.first()?)? else {
        return None;
    };

    Some(InnerBody {
        accumulator: reduction.accumulator,
        product: reduction.product,
        product_lhs: reduction.product_lhs,
        product_rhs: reduction.product_rhs,
        accumulate_temp: reduction.accumulate_temp,
        inner_update_temp: *inner_update_temp,
        lane_body: reduction
            .statement_indices
            .iter()
            .map(|index| block.statements.get(*index).cloned())
            .collect::<Option<Vec<_>>>()?,
        inner_update,
    })
}

#[derive(Clone)]
struct PointwisePattern {
    common_seed: Place,
    common: Operand,
    lane: Operand,
}

#[allow(clippy::too_many_arguments)]
fn analyze_grouped_update_accesses(
    alias: &crate::mir::analysis::alias::AliasFacts,
    region_defs: &HashSet<LocalId>,
    source_row: LocalId,
    outer_induction: LocalId,
    inner_induction: LocalId,
    inputs: &[Operand; 2],
    output: &Place,
) -> Result<PointwisePattern, Reject> {
    let [lhs, rhs] = inputs;
    let domain = [AffineConstraint::GreaterEqual(
        AffineExpr::term(outer_induction, 1)
            .sub(AffineExpr::term(source_row, 1))
            .sub(AffineExpr::constant(1)),
    )];
    let grouped = GroupedLaneAccesses::analyze(
        alias,
        output,
        &[(lhs, rhs)],
        region_defs,
        outer_induction,
        &[outer_induction, inner_induction],
        GROUPED_LANE_STEP,
        ScalarType::F32,
        &domain,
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
    let common_seed =
        address_seed_without_induction(common_place, inner_induction).ok_or(Reject::BodyShape)?;

    Ok(PointwisePattern {
        common_seed,
        common: role.invariant.clone(),
        lane: role.varying.clone(),
    })
}

fn address_seed_without_induction(place: &Place, induction: LocalId) -> Option<Place> {
    // The preceding affine-role check proves an induction coefficient of one.
    // MIR index strides are positive, so the flattened access can contain
    // exactly one direct unit-stride use of this induction. Replacing that use
    // with zero preserves every rank prefix while producing the row seed.
    let mut seed = place.clone();
    let mut replacements = 0;
    visit_place_operands_mut(&mut seed, &mut |operand| {
        if copied_local(operand) == Some(induction) {
            *operand = const_i32(0);
            replacements += 1;
        }
    });
    (replacements == 1).then_some(seed)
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

fn build_pointwise_jammed_inner_body<const LANES: usize>(
    candidate: &PointwiseCandidate,
    shared_value: LocalId,
    common_cursor: LocalId,
    lane_indices: &[LocalId; LANES],
    lane_factors: &[LocalId; LANES],
    lane_addresses: &[LocalId; LANES],
) -> Vec<Statement> {
    let shared_operand = copy_local(shared_value);
    let mut statements = vec![assign_local(
        shared_value,
        Rvalue::Use(Operand::Copy(Box::new(Place::Deref(common_cursor)))),
    )];
    for ((lane_index, lane_factor), lane_address) in
        lane_indices.iter().zip(lane_factors).zip(lane_addresses)
    {
        let lane_map = [
            (candidate.control.outer_induction, *lane_index),
            (candidate.address, *lane_address),
        ];
        let lane_operand = remap_operand(&candidate.lane_operand, &lane_map);
        // PERF: Replay the already-proven scalar region instead of rebuilding
        // a fixed mul/sub/store idiom. Replacing only the two classified loads
        // preserves statement order while retaining one shared load and four
        // preheader-materialized lane values in the hot grouped loop.
        for statement in &candidate.lane_body {
            let mut statement = remap_statement(statement, &lane_map);
            visit_statement_operands_mut(&mut statement, &mut |operand| {
                if operand == &candidate.common_operand {
                    *operand = shared_operand.clone();
                } else if operand == &lane_operand {
                    *operand = copy_local(*lane_factor);
                }
            });
            statements.push(statement);
        }
    }
    statements.push(assign_local(
        common_cursor,
        Rvalue::AddressOf(Place::Index {
            base: Box::new(Place::Deref(common_cursor)),
            index: const_i32(1),
            stride: 1,
            element: ScalarType::F32,
        }),
    ));
    statements.extend(candidate.inner_update.clone());
    statements
}

fn build_pointwise_lane_initializers<const LANES: usize>(
    candidate: &PointwiseCandidate,
    lane_indices: &[LocalId; LANES],
    lane_factors: &[LocalId; LANES],
) -> Vec<Statement> {
    let mut factors = Vec::with_capacity(LANES);
    for (lane_index, lane_factor) in lane_indices.iter().zip(lane_factors) {
        let factor_map = [(candidate.control.outer_induction, *lane_index)];
        factors.push(assign_local(
            *lane_factor,
            Rvalue::Use(remap_operand(&candidate.lane_operand, &factor_map)),
        ));
    }
    factors
}

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
    match candidate {
        Candidate::Reduction(schedule) => schedule.apply(function),
        Candidate::Pointwise(candidate) => apply_pointwise_candidate(function, candidate),
    }
}

fn apply_pointwise_candidate(
    function: &mut MirFunction,
    candidate: PointwiseCandidate,
) -> Result<(), CompileError> {
    let grouped_lane_indices =
        GroupedLaneLocals::with_first(function, candidate.control.outer_induction, MirType::I32);
    let shared_value = function.push_temp(MirType::F32);
    // PERF: A[j + lane][i] is invariant in k. Materializing the four factors
    // in the grouped preheader turns the hot factor-four body from nine loads
    // into the intended five (four destination loads plus one shared B[i][k]
    // load).
    let grouped_lane_factors: [LocalId; GROUPED_LANE_COUNT] =
        std::array::from_fn(|_| function.push_temp(MirType::F32));
    // Lane-private address locals preserve four independent affine streams.
    // The later loop-reduce stage owns cursor formation and its pressure gate.
    let grouped_lane_addresses = GroupedLaneLocals::with_first(
        function,
        candidate.address,
        MirType::Pointer {
            pointee: ScalarType::F32,
        },
    );
    let common_cursor = function.push_temp(MirType::Pointer {
        pointee: ScalarType::F32,
    });

    let [
        group_header,
        group_lane_one_guard,
        group_lane_two_guard,
        group_lane_three_guard,
        group_preheader,
        group_inner_header,
        group_body,
        group_latch,
    ] = function
        .next_block_ids()
        .ok_or_else(|| CompileError::new("too many MIR blocks for pointwise unroll-and-jam"))?;

    let grouped_body_statements = build_pointwise_jammed_inner_body(
        &candidate,
        shared_value,
        common_cursor,
        grouped_lane_indices.locals(),
        &grouped_lane_factors,
        grouped_lane_addresses.locals(),
    );
    let mut grouped_initializers = vec![assign_local(
        common_cursor,
        Rvalue::AddressOf(candidate.common_seed.clone()),
    )];
    grouped_initializers.extend(build_pointwise_lane_initializers(
        &candidate,
        grouped_lane_indices.locals(),
        &grouped_lane_factors,
    ));
    grouped_initializers.extend(candidate.control.inner_initializers.clone());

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
    let guards = [
        group_header,
        group_lane_one_guard,
        group_lane_two_guard,
        group_lane_three_guard,
        group_preheader,
    ];
    for lane in 0..GROUPED_LANE_COUNT {
        let mut statements = Vec::with_capacity(2);
        if lane != 0 {
            statements.push(assign_i32_add_const(
                grouped_lane_indices.locals()[lane],
                grouped_lane_indices.locals()[lane - 1],
                1,
            ));
        }
        statements.push(assign_i32_binary(
            candidate.control.outer_condition,
            MirBinaryOp::Lt,
            copy_local(grouped_lane_indices.locals()[lane]),
            candidate.control.bound.clone(),
        ));
        function.blocks.push(BasicBlock::switch_bool(
            statements,
            copy_local(candidate.control.outer_condition),
            candidate.control.outer_header,
            guards[lane + 1],
        ));
    }
    let latch = candidate.control.outer_step(GROUPED_LANE_STEP).to_vec();
    candidate
        .control
        .append_grouped_inner_loop(
            function,
            group_header,
            [group_preheader, group_inner_header, group_body, group_latch],
            grouped_initializers,
            grouped_body_statements,
            latch,
        )
        .then_some(())
        .ok_or_else(|| CompileError::new("unroll-and-jam preheader changed before rewrite"))
}
