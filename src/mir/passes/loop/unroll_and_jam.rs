use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::affine::{
    AffineConstraint, AffineExpr, AffineResolver, GroupedLaneAccesses,
};
use crate::mir::core::expr::{const_i32, copied_local, local_is_plain_i32, local_is_plain_scalar};
use crate::mir::core::lane_schedule::{
    GroupedLaneBody, GroupedLaneSchedule, GroupedReplaySchedule,
};
use crate::mir::core::liveness::{
    LOOP_INTEGER_PRESSURE_LIMIT, loop_integer_pressure_fits, peak_integer_pressure,
    peak_register_pressure,
};
use crate::mir::core::loop_shape::{
    CountedLoop, GROUPED_LANE_STEP, JammedLoopControl, analyze_perfect_counted_loop_nest,
    analyze_square_counted_loop_nest, clone_zero_initializers, find_multiply_add_reduction,
    match_accumulator_output_latch, unique_goto_preheader,
};
use crate::mir::core::scalar_transfer::ScalarReplayPolicy;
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
    Pointwise(GroupedReplaySchedule),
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
                let pointwise = matches!(candidate, Candidate::Pointwise(_));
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
        GROUPED_LANE_STEP,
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
        body: GroupedLaneBody::Reduction {
            lhs: body.lhs,
            rhs: body.rhs,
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
) -> Result<GroupedReplaySchedule, Reject> {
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
    if !counted.has_exact_inner_region([]) {
        return Err(Reject::NestShape);
    }
    let outer_guard = counted.outer;
    let inner_guard = counted.inner;
    let outer_preheader = outer_guard.preheader;
    let inner_preheader = inner_guard.preheader;
    let outer_values = counted.outer_values;
    let parent_guard = analyses
        .exact_forward_lt_loop(function, parent_loop)
        .ok_or(Reject::ControlShape)?;

    let outer_blocks = counted.outer_blocks;
    let defined = counted.outer_defs;

    if outer_guard.bound != inner_guard.bound || outer_guard.bound != parent_guard.bound {
        return Err(Reject::Domain);
    }
    let source_row =
        successor_start_source(function, analyses, outer_preheader, outer_guard.induction)
            .ok_or(Reject::InitializerShape)?;
    if parent_guard.induction != source_row || defined.contains(&source_row) {
        return Err(Reject::Domain);
    }
    if !parent_guard.has_zero_start_unit_step_from(parent_preheader)
        || outer_guard.step != 1
        || !inner_guard.has_zero_start_unit_step_from(inner_preheader)
    {
        return Err(Reject::Induction);
    }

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
        || !function
            .locals
            .get(body.address)
            .is_some_and(|decl| matches!(decl.ty, MirType::Pointer { .. }) && decl.object.is_none())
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

    Ok(GroupedReplaySchedule {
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
        body: body.lane_body,
        inner_update: body.inner_update,
        value_type: ScalarType::F32,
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
        || !lane_body
            .iter()
            .all(|statement| pointwise_statement_is_replayable(function, statement, address))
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
            local_is_plain_scalar(function, *destination, ScalarType::F32)
                && !matches!(rvalue, Rvalue::Binary { ty, .. } if *ty != ScalarType::F32)
                && !matches!(rvalue, Rvalue::Cast { to, .. } if *to != ScalarType::F32)
                && ScalarReplayPolicy::IndexedOrLocal { address }.accepts_rvalue(rvalue)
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

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
    match candidate {
        Candidate::Reduction(schedule) => schedule.apply(function),
        Candidate::Pointwise(schedule) => schedule.apply(function),
    }
}
