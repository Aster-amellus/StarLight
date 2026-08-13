use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::affine::{AffineExpr, AffineResolver, AffineValueFact};
use crate::mir::analysis::reaching_definition::ProgramPoint;
use crate::mir::core::expr::{
    assign_i32_binary, assigned_i32_binary, const_i32, copied_local, copy_local,
    operand_const_i32 as const_i32_operand, resolve_i32_comparison,
};
use crate::mir::core::liveness::peak_register_pressure;
use crate::mir::core::loop_facts::local_defined_in_blocks;
use crate::mir::core::loop_shape::{
    analyze_square_counted_loop_nest, loop_block_set, unique_goto_preheader,
};
use crate::mir::core::scalar_transfer::ScalarReplayPolicy;
use crate::mir::core::visit::{LocalAccessCounts, statement_defines_local};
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

/// Versions affine window guards into boundary-checked and interior loop paths.
pub struct LoopStencilInteriorVersioning;

// PERF: GreedyRA has 25 allocatable integer registers. Keep the same five-register
// backend reserve as unroll-and-jam; this rewrite adds only the condition, upper
// bound, and comparison scratch values to the original mutually exclusive loops.
const MAX_MIR_INTEGER_PRESSURE: usize = 20;
const NEW_GUARD_INTEGER_LIVE_UPPER_BOUND: usize = 3;
const MAX_FAST_STATEMENTS: usize = 32;
const CONDITION_NAME: &str = ".stencil.interior.condition";

impl MirPass for LoopStencilInteriorVersioning {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-stencil-interior-versioning",
            "STARLIGHT_DISABLE_LOOP_STENCIL_INTERIOR_VERSIONING",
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
                reaching: true,
                range: true,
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
        Domain => Capability, "rejected_domain",
        EmptyFastDomain => Capability, "rejected_empty_fast_domain",
        GuardShape => Capability, "rejected_guard_shape",
        Affine => Capability, "rejected_affine",
        SideEffect => Capability, "rejected_side_effect",
        ObservableGuard => Capability, "rejected_observable_guard",
        Growth => Profitability, "rejected_growth",
        Pressure => Profitability, "rejected_pressure",
    }
}

#[derive(Clone)]
struct Candidate {
    kr_preheader: BasicBlockId,
    kr_header: BasicBlockId,
    kc_preheader: BasicBlockId,
    kc_header: BasicBlockId,
    coordinate_prefix: Vec<Statement>,
    mac: BasicBlockId,
    kc_latch: BasicBlockId,
    kr_latch: BasicBlockId,
    output_latch: BasicBlockId,
    row: LocalId,
    column: LocalId,
    bound: Operand,
    extent: i32,
    lower_margin: i32,
    upper_margin: i32,
    skipped_guard_locals: Vec<LocalId>,
}

#[derive(Clone)]
struct ConditionBlock {
    block: BasicBlockId,
    prefix: Vec<Statement>,
    op: MirBinaryOp,
    lhs: Operand,
    rhs: Operand,
    false_target: BasicBlockId,
    true_target: BasicBlockId,
    defined_locals: Vec<LocalId>,
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let loops = analyses.loops();
    let nest = analyses.loop_nest();
    let local_counts = LocalAccessCounts::analyze(function);
    if function
        .blocks
        .iter()
        .any(|(block, _)| has_versioned_slow_entry(function, analyses.cfg(), block))
    {
        counters.inc("rejected_already_versioned");
    }

    for kc_id in 0..nest.len() {
        if !nest.is_innermost(kc_id) {
            continue;
        }
        let Some(kr_id) = nest.parent(kc_id) else {
            continue;
        };
        let Some(column_id) = nest.parent(kr_id) else {
            continue;
        };
        let Some(row_id) = nest.parent(column_id) else {
            continue;
        };
        if nest.children(row_id) != [column_id]
            || nest.children(column_id) != [kr_id]
            || nest.children(kr_id) != [kc_id]
        {
            continue;
        }
        let (Some(row_loop), Some(column_loop), Some(kr_loop), Some(kc_loop)) = (
            loops.loops.get(row_id),
            loops.loops.get(column_id),
            loops.loops.get(kr_id),
            loops.loops.get(kc_id),
        ) else {
            continue;
        };

        if unique_goto_preheader(function, analyses.cfg(), kr_loop)
            .is_some_and(|preheader| has_versioned_slow_entry(function, analyses.cfg(), preheader))
        {
            continue;
        }

        counters.inc("nests_seen");
        match match_candidate(
            function,
            analyses,
            row_loop,
            column_loop,
            kr_loop,
            kc_loop,
            &local_counts,
            counters,
        ) {
            Ok(candidate) => {
                apply_candidate(function, candidate)?;
                counters.inc("rewrites");
                // The snapshot describes the old CFG. One rewrite per function
                // prevents a later candidate from consuming stale loop/SCEV data.
                return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
            }
            Err(reject) => counters.inc(reject.counter_name()),
        }
    }
    Ok(ChangeSet::none())
}

#[allow(clippy::too_many_arguments)]
fn match_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    row_loop: &NaturalLoop,
    column_loop: &NaturalLoop,
    kr_loop: &NaturalLoop,
    kc_loop: &NaturalLoop,
    local_counts: &LocalAccessCounts,
    counters: &mut PassCounters,
) -> Result<Candidate, Reject> {
    let cfg = analyses.cfg();
    let output_nest =
        analyze_square_counted_loop_nest(function, cfg, analyses.scev(), row_loop, column_loop)
            .ok_or(Reject::ControlShape)?;
    let kernel_nest =
        analyze_square_counted_loop_nest(function, cfg, analyses.scev(), kr_loop, kc_loop)
            .ok_or(Reject::ControlShape)?;
    let row_guard = output_nest.outer;
    let column_guard = output_nest.inner;
    let kr_guard = kernel_nest.outer;
    let kc_guard = kernel_nest.inner;
    let row_latch = row_guard.latch;
    let column_latch = column_guard.latch;
    let kr_latch = kr_guard.latch;
    let kc_latch = kc_guard.latch;
    let column_preheader = column_guard.preheader;
    let kr_preheader = kr_guard.preheader;
    let kc_preheader = kc_guard.preheader;

    if column_guard.body != kr_preheader || kr_guard.exit != column_latch {
        return Err(Reject::ControlShape);
    }
    let extent = const_i32_operand(&kr_guard.bound).ok_or(Reject::Domain)?;
    if extent < 3 {
        return Err(Reject::Domain);
    }
    // PERF: When the shared row/column bound is a direct constant smaller
    // than K, no output coordinate can satisfy the interior-domain proof. A
    // runtime `N >= K` guard would always choose the old path and only add CFG.
    if const_i32_operand(&row_guard.bound).is_some_and(|bound| bound < extent) {
        return Err(Reject::EmptyFastDomain);
    }

    let mut guards = Vec::with_capacity(4);
    let mut guard_block = kc_guard.body;
    for _ in 0..4 {
        let guard =
            match_condition_block(function, guard_block, kc_preheader).ok_or(Reject::GuardShape)?;
        if guard.false_target != kc_latch {
            return Err(Reject::GuardShape);
        }
        guard_block = guard.true_target;
        guards.push(guard);
    }
    let mac = guard_block;
    if !matches!(
        function.blocks.get(mac).map(|block| &block.terminator),
        Some(Terminator::Goto(target)) if *target == kc_latch
    ) {
        return Err(Reject::ControlShape);
    }

    let expected_kc = guards
        .iter()
        .map(|guard| guard.block)
        .chain([kc_loop.header, mac, kc_latch])
        .collect::<HashSet<_>>();
    let mut expected_kr = expected_kc.clone();
    expected_kr.extend([kr_loop.header, kc_preheader, kr_latch]);
    let mut expected_column = expected_kr.clone();
    expected_column.extend([column_loop.header, kr_preheader, column_latch]);
    let mut expected_row = expected_column.clone();
    expected_row.extend([row_loop.header, column_preheader, row_latch]);
    if loop_block_set(kc_loop) != expected_kc
        || loop_block_set(kr_loop) != expected_kr
        || loop_block_set(column_loop) != expected_column
        || loop_block_set(row_loop) != expected_row
    {
        return Err(Reject::NestShape);
    }

    if !block_has_only_scalar_calculations(function, kc_preheader)
        || guards
            .iter()
            .flat_map(|guard| &guard.prefix)
            .any(|statement| !statement_is_scalar_calculation(statement))
    {
        return Err(Reject::SideEffect);
    }

    let coordinate_prefix = guards
        .iter()
        .flat_map(|guard| guard.prefix.iter().cloned())
        .collect::<Vec<_>>();
    let coordinates =
        classify_window_coordinates(&guards, &row_guard.bound).ok_or(Reject::GuardShape)?;
    let [first, second] = coordinates;
    let variables = [
        row_guard.induction,
        column_guard.induction,
        kr_guard.induction,
        kc_guard.induction,
    ];
    let reaching = analyses.reaching.as_ref().ok_or(Reject::Affine)?;
    let range = analyses.range.as_ref().ok_or(Reject::Affine)?;
    let resolve_coordinate = |coordinate: LocalId| {
        let guard = guards
            .iter()
            .find(|guard| copied_local(&guard.lhs) == Some(coordinate))?;
        let block = function.blocks.get(guard.block)?;
        let point = ProgramPoint::before_terminator(guard.block, block.statements.len());
        let resolver = AffineResolver::at_program_point(function, reaching, range, point)?;
        let AffineValueFact::Proven(value) =
            resolver.resolve_operand_fact(&copy_local(coordinate), &variables)
        else {
            return None;
        };
        // The expression classifies the original coordinate value; the fast
        // path copies that same MIR prefix instead of rebuilding a flattened
        // expression. Its interior guard proves the final mathematical value
        // representable, so wrapping intermediates remain semantically exact
        // modulo i32 and do not require an every-node no-wrap proof here.
        Some(value.into_expression())
    };
    let first_affine = resolve_coordinate(first).ok_or(Reject::Affine)?;
    let second_affine = resolve_coordinate(second).ok_or(Reject::Affine)?;
    let margins = interior_margins(
        &first_affine,
        row_guard.induction,
        kr_guard.induction,
        &second_affine,
        column_guard.induction,
        kc_guard.induction,
        extent,
    )
    .or_else(|| {
        interior_margins(
            &second_affine,
            row_guard.induction,
            kr_guard.induction,
            &first_affine,
            column_guard.induction,
            kc_guard.induction,
            extent,
        )
    })
    .ok_or(Reject::Affine)?;
    let (lower_margin, upper_margin) = margins;

    let guard_locals = guards
        .iter()
        .flat_map(|guard| &guard.defined_locals)
        .copied()
        .collect::<Vec<_>>();
    let distinct_guard_locals = guard_locals.iter().copied().collect::<HashSet<_>>();
    if distinct_guard_locals.len() != guard_locals.len()
        || !guard_locals
            .iter()
            .all(|local| local_counts.is_single_def_single_use(*local))
    {
        return Err(Reject::ObservableGuard);
    }

    let stability = analyses.try_value_stability().ok_or(Reject::SideEffect)?;
    let stable_bounds = stability.all_operands_are_loop_invariant(
        function,
        [
            (row_loop, &row_guard.bound),
            (column_loop, &column_guard.bound),
            (kr_loop, &kr_guard.bound),
            (kc_loop, &kc_guard.bound),
        ],
    );
    if local_defined_in_blocks(function, &kernel_nest.outer_blocks, row_guard.induction)
        || local_defined_in_blocks(function, &kernel_nest.outer_blocks, column_guard.induction)
        || !stable_bounds
    {
        return Err(Reject::SideEffect);
    }

    let copied_statements = [
        kr_loop.header,
        kc_preheader,
        kc_loop.header,
        mac,
        kc_latch,
        kr_latch,
    ]
    .into_iter()
    .filter_map(|block| function.blocks.get(block))
    .map(|block| block.statements.len())
    .sum::<usize>()
        + guards.iter().map(|guard| guard.prefix.len()).sum::<usize>();
    if copied_statements > MAX_FAST_STATEMENTS {
        return Err(Reject::Growth);
    }

    let row_blocks = loop_block_set(row_loop);
    let original_peak = peak_register_pressure(function, cfg, &row_blocks).integer;
    counters.add("candidate_integer_pressure", original_peak);
    let dispatch_blocks = HashSet::from([kr_preheader]);
    let projected_dispatch_peak = peak_register_pressure(function, cfg, &dispatch_blocks)
        .integer
        .saturating_add(NEW_GUARD_INTEGER_LIVE_UPPER_BOUND);
    counters.add(
        "projected_dispatch_integer_pressure",
        projected_dispatch_peak,
    );
    // The cloned loops reuse every original local and are mutually exclusive,
    // so their peak is unchanged. Only the dispatch grows; do not reject a
    // zero-spill baseline merely because it already exceeded the MIR reserve.
    if projected_dispatch_peak > original_peak.max(MAX_MIR_INTEGER_PRESSURE) {
        return Err(Reject::Pressure);
    }

    Ok(Candidate {
        kr_preheader,
        kr_header: kr_loop.header,
        kc_preheader,
        kc_header: kc_loop.header,
        coordinate_prefix,
        mac,
        kc_latch,
        kr_latch,
        output_latch: kr_guard.exit,
        row: row_guard.induction,
        column: column_guard.induction,
        bound: row_guard.bound.clone(),
        extent,
        lower_margin,
        upper_margin,
        skipped_guard_locals: guard_locals,
    })
}

fn has_versioned_slow_entry(
    function: &MirFunction,
    cfg: &crate::mir::analysis::Cfg,
    slow_preheader: BasicBlockId,
) -> bool {
    let Some(slow_entry) = function.blocks.get(slow_preheader) else {
        return false;
    };
    if !slow_entry.statements.is_empty() || !matches!(slow_entry.terminator, Terminator::Goto(_)) {
        return false;
    }
    let predecessors = cfg.predecessors(slow_preheader);
    predecessors.iter().copied().any(|predecessor| {
        let Some(block) = function.blocks.get(predecessor) else {
            return false;
        };
        let other = match &block.terminator {
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } if *false_target == slow_preheader && *true_target != slow_preheader => *true_target,
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } if *true_target == slow_preheader && *false_target != slow_preheader => *false_target,
            _ => return false,
        };
        predecessors.contains(&other)
    })
}

fn match_condition_block(
    function: &MirFunction,
    block_id: BasicBlockId,
    defining_block: BasicBlockId,
) -> Option<ConditionBlock> {
    let block = function.blocks.get(block_id)?;
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    let condition = copied_local(discr)?;
    let direct = resolve_i32_comparison(block, discr, |_| true).and_then(|comparison| {
        let Rvalue::Binary { op, lhs, rhs, .. } = comparison.rvalue else {
            return None;
        };
        let unresolved_wrapper = *op == MirBinaryOp::Ne
            && (copied_local(lhs).is_some() && const_i32_operand(rhs) == Some(0)
                || copied_local(rhs).is_some() && const_i32_operand(lhs) == Some(0));
        let suffix = usize::from(condition != comparison.destination);
        (!unresolved_wrapper
            && !comparison.inverted
            && !comparison.has_inverting_wrapper
            && block.statements.len() == comparison.statement_index + suffix + 1)
            .then(|| {
                (
                    *op,
                    lhs.clone(),
                    rhs.clone(),
                    block.statements[..comparison.statement_index].to_vec(),
                    vec![comparison.destination, condition],
                )
            })
    });
    let defining_block = function.blocks.get(defining_block)?;
    let (op, lhs, rhs, prefix, mut defined_locals) = if let Some(direct) = direct {
        direct
    } else if let Some((op, lhs, rhs)) = comparison_definition(defining_block, condition) {
        (op, lhs, rhs, block.statements.clone(), vec![condition])
    } else {
        let wrapper = block.statements.last()?;
        let (wrapper_destination, comparison) = assigned_ne_zero(wrapper)?;
        if wrapper_destination != condition {
            return None;
        }
        let (op, lhs, rhs) = comparison_definition(defining_block, comparison)?;
        (
            op,
            lhs,
            rhs,
            block.statements[..block.statements.len() - 1].to_vec(),
            vec![comparison, condition],
        )
    };
    defined_locals.sort_by_key(|local| local.raw());
    defined_locals.dedup();
    Some(ConditionBlock {
        block: block_id,
        prefix,
        op,
        lhs,
        rhs,
        false_target: *false_target,
        true_target: *true_target,
        defined_locals,
    })
}

fn comparison_definition(
    block: &BasicBlock,
    destination: LocalId,
) -> Option<(MirBinaryOp, Operand, Operand)> {
    let comparison = resolve_i32_comparison(block, &copy_local(destination), |_| true)?;
    if comparison.inverted || comparison.has_inverting_wrapper {
        return None;
    }
    let Rvalue::Binary { op, lhs, rhs, .. } = comparison.rvalue else {
        return None;
    };
    Some((*op, lhs.clone(), rhs.clone()))
}

fn classify_window_coordinates(guards: &[ConditionBlock], bound: &Operand) -> Option<[LocalId; 2]> {
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    for guard in guards {
        let local = copied_local(&guard.lhs)?;
        let coordinates = match guard.op {
            MirBinaryOp::Ge if const_i32_operand(&guard.rhs) == Some(0) => &mut lower,
            MirBinaryOp::Lt if &guard.rhs == bound => &mut upper,
            _ => return None,
        };
        if coordinates.contains(&local) {
            return None;
        }
        coordinates.push(local);
    }
    lower.sort_by_key(|local| local.raw());
    upper.sort_by_key(|local| local.raw());
    if lower != upper {
        return None;
    }
    match lower.as_slice() {
        [first, second] => Some([*first, *second]),
        _ => None,
    }
}

fn assigned_ne_zero(statement: &Statement) -> Option<(LocalId, LocalId)> {
    let (destination, lhs, rhs) = assigned_i32_binary(statement, MirBinaryOp::Ne)?;
    copied_local(lhs)
        .filter(|_| const_i32_operand(rhs) == Some(0))
        .or_else(|| copied_local(rhs).filter(|_| const_i32_operand(lhs) == Some(0)))
        .map(|source| (destination, source))
}

#[allow(clippy::too_many_arguments)]
fn interior_margins(
    row: &AffineExpr,
    row_induction: LocalId,
    kr: LocalId,
    column: &AffineExpr,
    column_induction: LocalId,
    kc: LocalId,
    extent: i32,
) -> Option<(i32, i32)> {
    if row.overflowed()
        || column.overflowed()
        || row.coeff(row_induction) != 1
        || row.coeff(kr) != 1
        || column.coeff(column_induction) != 1
        || column.coeff(kc) != 1
        || row.locals().len() != 2
        || column.locals().len() != 2
        || row.constant_value() != column.constant_value()
    {
        return None;
    }
    let offset = i32::try_from(row.constant_value()).ok()?;
    let lower = offset.checked_neg()?;
    let upper = extent.checked_sub(1)?.checked_add(offset)?;
    (lower >= 0 && upper >= 0).then_some((lower, upper))
}

fn block_has_only_scalar_calculations(function: &MirFunction, block: BasicBlockId) -> bool {
    function.blocks.get(block).is_some_and(|block| {
        block.statements.iter().all(statement_is_scalar_calculation)
            && matches!(block.terminator, Terminator::Goto(_))
    })
}

fn statement_is_scalar_calculation(statement: &Statement) -> bool {
    let Statement::Assign {
        place: Place::Local(_),
        rvalue,
    } = statement
    else {
        return false;
    };
    ScalarReplayPolicy::DirectCopy.accepts_rvalue(rvalue)
}

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
    let kr_header = clone_block(function, candidate.kr_header)?;
    let mut kc_preheader = clone_block(function, candidate.kc_preheader)?;
    let kc_header = clone_block(function, candidate.kc_header)?;
    let mac = clone_block(function, candidate.mac)?;
    let kc_latch = clone_block(function, candidate.kc_latch)?;
    let kr_latch = clone_block(function, candidate.kr_latch)?;

    let condition = function.push_named_temp(CONDITION_NAME, MirType::I32);
    let upper = function.push_named_temp(".stencil.interior.upper", MirType::I32);
    let scratch = function.push_named_temp(".stencil.interior.scratch", MirType::I32);

    // LICM may have moved row-only guard comparisons into the kc preheader.
    // Their unique-use proof above makes them dead on the branch-free copy.
    kc_preheader.statements.retain(|statement| {
        !candidate
            .skipped_guard_locals
            .iter()
            .any(|local| statement_defines_local(statement, *local))
    });

    let ids @ [
        fast_kr_header,
        fast_kc_preheader,
        fast_kc_header,
        fast_coordinate,
        fast_mac,
        fast_kc_latch,
        fast_kr_latch,
        interior_guard,
        slow_entry,
    ] = function
        .next_block_ids()
        .ok_or_else(|| CompileError::new("too many MIR blocks for stencil versioning"))?;

    let interior_statements = interior_guard_statements(&candidate, condition, upper, scratch);
    let blocks = [
        BasicBlock::switch_bool(
            kr_header.statements,
            loop_condition_operand(&kr_header.terminator)?,
            candidate.output_latch,
            fast_kc_preheader,
        ),
        BasicBlock::goto(kc_preheader.statements, fast_kc_header),
        BasicBlock::switch_bool(
            kc_header.statements,
            loop_condition_operand(&kc_header.terminator)?,
            fast_kr_latch,
            fast_coordinate,
        ),
        BasicBlock::goto(candidate.coordinate_prefix, fast_mac),
        BasicBlock::goto(mac.statements, fast_kc_latch),
        BasicBlock::goto(kc_latch.statements, fast_kc_header),
        BasicBlock::goto(kr_latch.statements, fast_kr_header),
        BasicBlock::switch_bool(
            interior_statements,
            copy_local(condition),
            slow_entry,
            fast_kr_header,
        ),
        BasicBlock::goto(Vec::new(), candidate.kr_header),
    ];
    for (expected, block) in ids.into_iter().zip(blocks) {
        let pushed = function.blocks.push(block);
        if pushed != expected {
            return Err(CompileError::new(
                "internal error: stencil versioning block allocation changed",
            ));
        }
    }

    let Some(preheader) = function.blocks.get_mut(candidate.kr_preheader) else {
        return Err(CompileError::new(
            "internal error: missing stencil kr preheader",
        ));
    };
    if preheader.terminator != Terminator::Goto(candidate.kr_header) {
        return Err(CompileError::new(
            "internal error: stencil kr preheader changed before rewrite",
        ));
    }

    // PERF: Every interior output previously paid four short-circuit bounds
    // branches for each K*K tap. This one dispatch removes those branches from
    // the hot copy while retaining the original checked loop for the boundary.
    //
    // The extent check dominates `N - upper_margin`. For
    // lower_margin + upper_margin + 1 = extent, N >= extent proves that
    // subtraction cannot underflow. Together with
    //   lower_margin <= r,c < N-upper_margin and 0 <= kr,kc < extent
    // it implies 0 <= r+kr-lower_margin,c+kc-lower_margin < N. MIR i32
    // add/sub is wrapping, but these final mathematical values are
    // representable, so the modulo result equals the proved in-range value
    // even if an intermediate addition wraps.
    preheader.statements.push(assign_i32_binary(
        condition,
        MirBinaryOp::Ge,
        candidate.bound.clone(),
        const_i32(candidate.extent),
    ));
    preheader.terminator = Terminator::SwitchBool {
        discr: copy_local(condition),
        false_target: slow_entry,
        true_target: interior_guard,
    };
    Ok(())
}

fn interior_guard_statements(
    candidate: &Candidate,
    condition: LocalId,
    upper: LocalId,
    scratch: LocalId,
) -> Vec<Statement> {
    vec![
        assign_i32_binary(
            upper,
            MirBinaryOp::Sub,
            candidate.bound.clone(),
            const_i32(candidate.upper_margin),
        ),
        assign_i32_binary(
            condition,
            MirBinaryOp::Ge,
            copy_local(candidate.row),
            const_i32(candidate.lower_margin),
        ),
        assign_i32_binary(
            scratch,
            MirBinaryOp::Lt,
            copy_local(candidate.row),
            copy_local(upper),
        ),
        assign_i32_binary(
            condition,
            MirBinaryOp::BitAnd,
            copy_local(condition),
            copy_local(scratch),
        ),
        assign_i32_binary(
            scratch,
            MirBinaryOp::Ge,
            copy_local(candidate.column),
            const_i32(candidate.lower_margin),
        ),
        assign_i32_binary(
            condition,
            MirBinaryOp::BitAnd,
            copy_local(condition),
            copy_local(scratch),
        ),
        assign_i32_binary(
            scratch,
            MirBinaryOp::Lt,
            copy_local(candidate.column),
            copy_local(upper),
        ),
        assign_i32_binary(
            condition,
            MirBinaryOp::BitAnd,
            copy_local(condition),
            copy_local(scratch),
        ),
    ]
}

fn clone_block(function: &MirFunction, block: BasicBlockId) -> Result<BasicBlock, CompileError> {
    function
        .blocks
        .get(block)
        .cloned()
        .ok_or_else(|| CompileError::new("internal error: missing stencil block"))
}

fn loop_condition_operand(terminator: &Terminator) -> Result<Operand, CompileError> {
    let Terminator::SwitchBool { discr, .. } = terminator else {
        return Err(CompileError::new(
            "internal error: stencil loop header lost its condition",
        ));
    };
    Ok(discr.clone())
}
