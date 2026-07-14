use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::affine::AffineExpr;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::scev::{ScevAnalysis, ScevValue};
use crate::mir::analysis::{DominatorTree, NaturalLoop};
use crate::mir::core::expr::{binary_i32, const_i32, copy_local};
use crate::mir::core::liveness::peak_integer_pressure;
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::visit::{visit_statement_use_locals, visit_terminator_use_locals};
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

/// Versions a canonical odd-square stencil into boundary-checked and interior paths.
pub struct LoopStencilInteriorVersioning;

// PERF: GreedyRA has 25 allocatable integer registers. Keep the same five-register
// backend reserve as unroll-and-jam; this rewrite adds only the condition, upper
// bound, and comparison scratch values to the original mutually exclusive loops.
const MAX_MIR_INTEGER_PRESSURE: usize = 20;
const NEW_GUARD_INTEGER_LIVE_UPPER_BOUND: usize = 3;
const MAX_FAST_STATEMENTS: usize = 32;
const VERSION_MARKER_PREFIX: &str = ".stencil.interior.condition";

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
    Induction,
    Domain,
    EmptyFastDomain,
    GuardShape,
    Affine,
    SideEffect,
    ObservableGuard,
    BodyShape,
    Growth,
    Pressure,
}

impl Reject {
    const fn counter(self) -> &'static str {
        match self {
            Self::ControlShape => "rejected_control_shape",
            Self::NestShape => "rejected_nest_shape",
            Self::Induction => "rejected_induction",
            Self::Domain => "rejected_domain",
            Self::EmptyFastDomain => "rejected_empty_fast_domain",
            Self::GuardShape => "rejected_guard_shape",
            Self::Affine => "rejected_affine",
            Self::SideEffect => "rejected_side_effect",
            Self::ObservableGuard => "rejected_observable_guard",
            Self::BodyShape => "rejected_body_shape",
            Self::Growth => "rejected_growth",
            Self::Pressure => "rejected_pressure",
        }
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
    pad: i32,
    marker_name: String,
    skipped_guard_locals: Vec<LocalId>,
}

#[derive(Clone)]
struct LoopGuard {
    induction: LocalId,
    bound: Operand,
    body: BasicBlockId,
    exit: BasicBlockId,
}

#[derive(Clone)]
struct ConditionBlock {
    prefix: Vec<Statement>,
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
    if function.locals.iter().any(|(_, local)| {
        local
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(VERSION_MARKER_PREFIX))
    }) {
        // This is diagnostic only: per-nest checks below suppress a repeated
        // rewrite without preventing an independent stencil in the function.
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
            counters,
        ) {
            Ok(candidate) => {
                apply_candidate(function, candidate)?;
                counters.inc("rewrites");
                // The snapshot describes the old CFG. One rewrite per function
                // prevents a later candidate from consuming stale loop/SCEV data.
                return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
            }
            Err(reject) => counters.inc(reject.counter()),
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
    counters: &mut PassCounters,
) -> Result<Candidate, Reject> {
    let cfg = analyses.cfg();
    let row_preheader =
        unique_goto_preheader(function, cfg, row_loop).ok_or(Reject::ControlShape)?;
    let column_preheader =
        unique_goto_preheader(function, cfg, column_loop).ok_or(Reject::ControlShape)?;
    let kr_preheader = unique_goto_preheader(function, cfg, kr_loop).ok_or(Reject::ControlShape)?;
    let kc_preheader = unique_goto_preheader(function, cfg, kc_loop).ok_or(Reject::ControlShape)?;

    let row_guard = match_loop_guard(function, row_loop.header).ok_or(Reject::ControlShape)?;
    let column_guard =
        match_loop_guard(function, column_loop.header).ok_or(Reject::ControlShape)?;
    let kr_guard = match_loop_guard(function, kr_loop.header).ok_or(Reject::ControlShape)?;
    let kc_guard = match_loop_guard(function, kc_loop.header).ok_or(Reject::ControlShape)?;

    if row_guard.body != column_preheader
        || column_guard.body != kr_preheader
        || column_guard.exit != row_loop.latch
        || kr_guard.body != kc_preheader
        || kr_guard.exit != column_loop.latch
        || kc_guard.exit != kr_loop.latch
        || !plain_backedge(function, row_loop)
        || !plain_backedge(function, column_loop)
        || !plain_backedge(function, kr_loop)
        || !plain_backedge(function, kc_loop)
    {
        return Err(Reject::ControlShape);
    }
    if row_guard.bound != column_guard.bound {
        return Err(Reject::Domain);
    }
    let extent = const_i32_operand(&kr_guard.bound).ok_or(Reject::Domain)?;
    if extent < 3 || extent % 2 == 0 || kc_guard.bound != kr_guard.bound {
        return Err(Reject::Domain);
    }
    // PERF: When the shared row/column bound is a direct constant smaller
    // than K, no output coordinate can satisfy the interior-domain proof. A
    // runtime `N >= K` guard would always choose the old path and only add CFG.
    if const_i32_operand(&row_guard.bound).is_some_and(|bound| bound < extent) {
        return Err(Reject::EmptyFastDomain);
    }

    require_zero_based_unit_induction(
        analyses.scev(),
        row_loop,
        row_guard.induction,
        row_preheader,
        function,
    )?;
    require_zero_based_unit_induction(
        analyses.scev(),
        column_loop,
        column_guard.induction,
        column_preheader,
        function,
    )?;
    require_zero_based_unit_induction(
        analyses.scev(),
        kr_loop,
        kr_guard.induction,
        kr_preheader,
        function,
    )?;
    require_zero_based_unit_induction(
        analyses.scev(),
        kc_loop,
        kc_guard.induction,
        kc_preheader,
        function,
    )?;

    let row_lower = match_condition_block(function, kc_guard.body, MirBinaryOp::Ge)
        .or_else(|| {
            match_hoisted_condition_block(function, kc_guard.body, MirBinaryOp::Ge, kc_preheader)
        })
        .ok_or(Reject::GuardShape)?;
    if copied_local(&row_lower.rhs).is_some()
        || const_i32_operand(&row_lower.rhs) != Some(0)
        || copied_local(&row_lower.lhs).is_none()
        || row_lower.false_target != kc_loop.latch
    {
        return Err(Reject::GuardShape);
    }
    let row_value = copied_local(&row_lower.lhs).ok_or(Reject::GuardShape)?;
    let row_upper = match_condition_block(function, row_lower.true_target, MirBinaryOp::Lt)
        .or_else(|| {
            match_hoisted_condition_block(
                function,
                row_lower.true_target,
                MirBinaryOp::Lt,
                kc_preheader,
            )
        })
        .ok_or(Reject::GuardShape)?;
    let column_lower = match_condition_block(function, row_upper.true_target, MirBinaryOp::Ge)
        .ok_or(Reject::GuardShape)?;
    let column_upper = match_condition_block(function, column_lower.true_target, MirBinaryOp::Lt)
        .ok_or(Reject::GuardShape)?;
    if !row_upper.prefix.is_empty()
        || !column_lower.prefix.is_empty()
        || !column_upper.prefix.is_empty()
        || copied_local(&row_upper.lhs) != Some(row_value)
        || row_upper.rhs != row_guard.bound
        || row_upper.false_target != kc_loop.latch
        || const_i32_operand(&column_lower.rhs) != Some(0)
        || column_lower.false_target != kc_loop.latch
        || column_upper.false_target != kc_loop.latch
        || column_upper.rhs != row_guard.bound
    {
        return Err(Reject::GuardShape);
    }
    let column_value = copied_local(&column_lower.lhs).ok_or(Reject::GuardShape)?;
    if copied_local(&column_upper.lhs) != Some(column_value) {
        return Err(Reject::GuardShape);
    }
    let mac = column_upper.true_target;
    if !matches!(
        function.blocks.get(mac).map(|block| &block.terminator),
        Some(Terminator::Goto(target)) if *target == kc_loop.latch
    ) {
        return Err(Reject::ControlShape);
    }

    let marker_name = next_version_marker_name(function);
    let expected_kc = HashSet::from([
        kc_loop.header,
        kc_guard.body,
        row_lower.true_target,
        row_upper.true_target,
        column_lower.true_target,
        mac,
        kc_loop.latch,
    ]);
    let mut expected_kr = expected_kc.clone();
    expected_kr.extend([kr_loop.header, kc_preheader, kr_loop.latch]);
    let mut expected_column = expected_kr.clone();
    expected_column.extend([column_loop.header, kr_preheader, column_loop.latch]);
    let mut expected_row = expected_column.clone();
    expected_row.extend([row_loop.header, column_preheader, row_loop.latch]);
    if loop_blocks(kc_loop) != expected_kc
        || loop_blocks(kr_loop) != expected_kr
        || loop_blocks(column_loop) != expected_column
        || loop_blocks(row_loop) != expected_row
    {
        return Err(Reject::NestShape);
    }

    let accumulator = match_output_latch(
        function,
        column_loop.latch,
        column_loop.header,
        column_guard.induction,
    )
    .ok_or(Reject::BodyShape)?;
    if !match_mac_body(function, mac, accumulator, kc_loop.latch) {
        return Err(Reject::BodyShape);
    }
    if !match_exact_initializers(
        function,
        column_preheader,
        column_guard.induction,
        kr_preheader,
        kr_guard.induction,
        accumulator,
    ) {
        return Err(Reject::BodyShape);
    }
    if !block_has_only_scalar_calculations(function, kc_preheader)
        || !row_lower.prefix.iter().all(statement_is_scalar_calculation)
    {
        return Err(Reject::SideEffect);
    }

    let row_affine = affine_for_local_in_block(
        function,
        analyses.dom(),
        kc_preheader,
        row_value,
        &[row_guard.induction, kr_guard.induction],
    )
    .ok_or(Reject::Affine)?;
    let column_affine = affine_for_local_in_statements(
        function,
        analyses.dom(),
        kc_guard.body,
        &row_lower.prefix,
        column_value,
        &[column_guard.induction, kc_guard.induction],
    )
    .ok_or(Reject::Affine)?;
    let pad = exact_symmetric_pad(
        &row_affine,
        row_guard.induction,
        kr_guard.induction,
        &column_affine,
        column_guard.induction,
        kc_guard.induction,
        extent,
    )
    .ok_or(Reject::Affine)?;

    let guard_locals = row_lower
        .defined_locals
        .iter()
        .chain(&row_upper.defined_locals)
        .chain(&column_lower.defined_locals)
        .chain(&column_upper.defined_locals)
        .copied()
        .collect::<Vec<_>>();
    let distinct_guard_locals = guard_locals.iter().copied().collect::<HashSet<_>>();
    if distinct_guard_locals.len() != guard_locals.len()
        || !guard_locals.iter().all(|local| {
            local_def_count(function, *local) == 1 && local_use_count(function, *local) == 1
        })
    {
        return Err(Reject::ObservableGuard);
    }

    if local_defined_in_loop(function, kr_loop, row_guard.induction)
        || local_defined_in_loop(function, kr_loop, column_guard.induction)
        || !bound_is_stable_in_loop(function, analyses.alias(), kr_loop, &row_guard.bound)
    {
        return Err(Reject::SideEffect);
    }

    let copied_statements = [
        kr_loop.header,
        kc_preheader,
        kc_loop.header,
        mac,
        kc_loop.latch,
        kr_loop.latch,
    ]
    .into_iter()
    .filter_map(|block| function.blocks.get(block))
    .map(|block| block.statements.len())
    .sum::<usize>()
        + row_lower.prefix.len();
    if copied_statements > MAX_FAST_STATEMENTS {
        return Err(Reject::Growth);
    }

    let row_blocks = loop_blocks(row_loop);
    let original_peak = peak_integer_pressure(function, cfg, &row_blocks);
    counters.add("candidate_integer_pressure", original_peak);
    let dispatch_blocks = HashSet::from([kr_preheader]);
    let projected_dispatch_peak = peak_integer_pressure(function, cfg, &dispatch_blocks)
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
        coordinate_prefix: row_lower.prefix,
        mac,
        kc_latch: kc_loop.latch,
        kr_latch: kr_loop.latch,
        output_latch: column_loop.latch,
        row: row_guard.induction,
        column: column_guard.induction,
        bound: row_guard.bound,
        extent,
        pad,
        marker_name,
        skipped_guard_locals: guard_locals,
    })
}

fn next_version_marker_name(function: &MirFunction) -> String {
    let serial = function
        .locals
        .iter()
        .filter(|(_, local)| {
            local
                .name
                .as_deref()
                .is_some_and(|name| name.starts_with(VERSION_MARKER_PREFIX))
        })
        .count();
    format!("{VERSION_MARKER_PREFIX}.{serial}")
}

fn has_versioned_slow_entry(
    function: &MirFunction,
    cfg: &crate::mir::analysis::Cfg,
    slow_preheader: BasicBlockId,
) -> bool {
    cfg.predecessors(slow_preheader)
        .iter()
        .copied()
        .any(|predecessor| {
            let Some(block) = function.blocks.get(predecessor) else {
                return false;
            };
            let is_dispatch_edge = matches!(
                block.terminator,
                Terminator::SwitchBool {
                    false_target,
                    true_target,
                    ..
                } if (false_target == slow_preheader) != (true_target == slow_preheader)
            );
            is_dispatch_edge
                && block.statements.iter().any(|statement| {
                    statement_defined_local(statement).is_some_and(|local| {
                        function.locals.get(local).is_some_and(|declaration| {
                            declaration
                                .name
                                .as_deref()
                                .is_some_and(|name| name.starts_with(VERSION_MARKER_PREFIX))
                        })
                    })
                })
        })
}

fn match_loop_guard(function: &MirFunction, header: BasicBlockId) -> Option<LoopGuard> {
    let condition = match_condition_block(function, header, MirBinaryOp::Lt)?;
    let induction = copied_local(&condition.lhs)?;
    if !condition.prefix.is_empty()
        || !matches!(&condition.rhs, Operand::Const(_) | Operand::Copy(_))
    {
        return None;
    }
    Some(LoopGuard {
        induction,
        bound: condition.rhs,
        body: condition.true_target,
        exit: condition.false_target,
    })
}

fn match_condition_block(
    function: &MirFunction,
    block_id: BasicBlockId,
    expected_op: MirBinaryOp,
) -> Option<ConditionBlock> {
    let block = function.blocks.get(block_id)?;
    let len = block.statements.len();
    let first_candidate = len.saturating_sub(2);
    for comparison_index in first_candidate..len {
        let Statement::Assign {
            place: Place::Local(comparison),
            rvalue:
                Rvalue::Binary {
                    op,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                },
        } = block.statements.get(comparison_index)?
        else {
            continue;
        };
        if *op != expected_op {
            continue;
        }
        let tail = &block.statements[comparison_index + 1..];
        let (condition, mut defined_locals) = match tail {
            [] => (*comparison, vec![*comparison]),
            [
                Statement::Assign {
                    place: Place::Local(condition),
                    rvalue: Rvalue::Use(source),
                },
            ] if copied_local(source) == Some(*comparison) => {
                (*condition, vec![*comparison, *condition])
            }
            [
                Statement::Assign {
                    place: Place::Local(condition),
                    rvalue:
                        Rvalue::Binary {
                            op: MirBinaryOp::Ne,
                            lhs: bool_lhs,
                            rhs: bool_rhs,
                            ty: ScalarType::I32,
                        },
                },
            ] if (copied_local(bool_lhs) == Some(*comparison)
                && const_i32_operand(bool_rhs) == Some(0))
                || (copied_local(bool_rhs) == Some(*comparison)
                    && const_i32_operand(bool_lhs) == Some(0)) =>
            {
                (*condition, vec![*comparison, *condition])
            }
            _ => continue,
        };
        defined_locals.dedup();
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
        return Some(ConditionBlock {
            prefix: block.statements[..comparison_index].to_vec(),
            lhs: lhs.clone(),
            rhs: rhs.clone(),
            false_target: *false_target,
            true_target: *true_target,
            defined_locals,
        });
    }
    None
}

fn match_hoisted_condition_block(
    function: &MirFunction,
    block_id: BasicBlockId,
    expected_op: MirBinaryOp,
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
    let defining_block = function.blocks.get(defining_block)?;
    let direct = comparison_definition(defining_block, condition, expected_op);
    let (lhs, rhs, prefix, defined_locals) = if let Some((lhs, rhs)) = direct {
        (lhs, rhs, block.statements.clone(), vec![condition])
    } else {
        let wrapper = block.statements.last()?;
        let (wrapper_destination, comparison) = assigned_ne_zero(wrapper)?;
        if wrapper_destination != condition {
            return None;
        }
        let (lhs, rhs) = comparison_definition(defining_block, comparison, expected_op)?;
        (
            lhs,
            rhs,
            block.statements[..block.statements.len() - 1].to_vec(),
            vec![comparison, condition],
        )
    };
    Some(ConditionBlock {
        prefix,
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
    expected_op: MirBinaryOp,
) -> Option<(Operand, Operand)> {
    let mut definition = None;
    for statement in &block.statements {
        let Statement::Assign {
            place: Place::Local(current),
            rvalue:
                Rvalue::Binary {
                    op,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                },
        } = statement
        else {
            continue;
        };
        if *current == destination && *op == expected_op {
            if definition.is_some() {
                return None;
            }
            definition = Some((lhs.clone(), rhs.clone()));
        }
    }
    definition
}

fn assigned_ne_zero(statement: &Statement) -> Option<(LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Ne,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    if let (Some(source), Some(0)) = (copied_local(lhs), const_i32_operand(rhs)) {
        return Some((*destination, source));
    }
    let (Some(source), Some(0)) = (copied_local(rhs), const_i32_operand(lhs)) else {
        return None;
    };
    Some((*destination, source))
}

fn require_zero_based_unit_induction(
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
        || latest_local_definition_is_zero(function, preheader, induction) != Some(true)
    {
        return Err(Reject::Induction);
    }
    Ok(())
}

fn latest_local_definition_is_zero(
    function: &MirFunction,
    block: BasicBlockId,
    local: LocalId,
) -> Option<bool> {
    function
        .blocks
        .get(block)?
        .statements
        .iter()
        .rev()
        .find_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } if *destination == local => Some(matches!(
                rvalue,
                Rvalue::Use(Operand::Const(ConstValue::I32(0)))
            )),
            _ => None,
        })
}

fn match_exact_initializers(
    function: &MirFunction,
    column_preheader: BasicBlockId,
    column: LocalId,
    kr_preheader: BasicBlockId,
    kr: LocalId,
    accumulator: LocalId,
) -> bool {
    let Some(column_block) = function.blocks.get(column_preheader) else {
        return false;
    };
    let Some(column_init) = column_block.statements.first() else {
        return false;
    };
    if assigned_const(column_init) != Some((column, 0))
        || !column_block.statements[1..]
            .iter()
            .all(statement_is_scalar_calculation)
    {
        return false;
    }
    let Some(kr_block) = function.blocks.get(kr_preheader) else {
        return false;
    };
    let [accumulator_init, kr_init] = kr_block.statements.as_slice() else {
        return false;
    };
    assigned_const(accumulator_init) == Some((accumulator, 0))
        && assigned_const(kr_init) == Some((kr, 0))
}

fn match_output_latch(
    function: &MirFunction,
    latch: BasicBlockId,
    header: BasicBlockId,
    column: LocalId,
) -> Option<LocalId> {
    let block = function.blocks.get(latch)?;
    let split = block.statements.len().checked_sub(3)?;
    let prefix = &block.statements[..split];
    let [output, update, copy] = &block.statements[split..] else {
        return None;
    };
    if !prefix.iter().all(statement_is_scalar_calculation) {
        return None;
    }
    let Statement::Assign {
        place: Place::Index { .. },
        rvalue: Rvalue::Use(value),
    } = output
    else {
        return None;
    };
    let accumulator = copied_local(value)?;
    let (next, base, amount) = assigned_add_const(update)?;
    if base != column
        || amount != 1
        || assigned_copy(copy) != Some((column, next))
        || !matches!(block.terminator, Terminator::Goto(target) if target == header)
    {
        return None;
    }
    Some(accumulator)
}

fn match_mac_body(
    function: &MirFunction,
    block_id: BasicBlockId,
    accumulator: LocalId,
    latch: BasicBlockId,
) -> bool {
    let Some(block) = function.blocks.get(block_id) else {
        return false;
    };
    if !matches!(block.terminator, Terminator::Goto(target) if target == latch)
        || !block.statements.iter().all(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(_),
                    ..
                }
            )
        })
    {
        return false;
    }
    let Some([add, accumulate]) = block
        .statements
        .get(block.statements.len().saturating_sub(2)..)
    else {
        return false;
    };
    let Statement::Assign {
        place: Place::Local(sum_temp),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = add
    else {
        return false;
    };
    let product = if copied_local(lhs) == Some(accumulator) {
        copied_local(rhs)
    } else if copied_local(rhs) == Some(accumulator) {
        copied_local(lhs)
    } else {
        None
    };
    let Some(product) = product else {
        return false;
    };
    if assigned_copy(accumulate) != Some((accumulator, *sum_temp)) {
        return false;
    }
    block.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(destination),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Mul,
                    lhs: Operand::Copy(lhs),
                    rhs: Operand::Copy(rhs),
                    ty: ScalarType::I32,
                },
            } if *destination == product
                && matches!(lhs.as_ref(), Place::Index { .. })
                && matches!(rhs.as_ref(), Place::Index { .. })
        )
    })
}

fn affine_for_local_in_block(
    function: &MirFunction,
    doms: &DominatorTree,
    block: BasicBlockId,
    target: LocalId,
    variables: &[LocalId],
) -> Option<AffineExpr> {
    let statements = &function.blocks.get(block)?.statements;
    affine_for_local_in_statements(function, doms, block, statements, target, variables)
}

fn affine_for_local_in_statements(
    function: &MirFunction,
    doms: &DominatorTree,
    block: BasicBlockId,
    statements: &[Statement],
    target: LocalId,
    variables: &[LocalId],
) -> Option<AffineExpr> {
    // The target is used after this prefix. Resolve its operands at the target
    // definition point instead of collecting orderless definitions from the
    // whole block; a later assignment must never satisfy an earlier use.
    let definition = unique_local_definition(statements, target).ok()??;
    let mut visiting = HashSet::from([target]);
    affine_rvalue(
        function,
        doms,
        block,
        definition.rvalue,
        variables,
        statements,
        definition.statement_index,
        &mut visiting,
        0,
    )
}

#[derive(Clone, Copy)]
struct LocalDefinition<'a> {
    statement_index: usize,
    rvalue: &'a Rvalue,
}

/// Finds one scalar assignment while preserving its position in the block.
///
/// A zero-initialization or a second assignment is ambiguous for this bounded
/// affine matcher, so it is rejected instead of guessing a reaching value.
fn unique_local_definition<'a>(
    statements: &'a [Statement],
    local: LocalId,
) -> Result<Option<LocalDefinition<'a>>, ()> {
    let mut definition = None;
    for (statement_index, statement) in statements.iter().enumerate() {
        match statement {
            Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } if *destination == local => {
                if definition.is_some() {
                    return Err(());
                }
                definition = Some(LocalDefinition {
                    statement_index,
                    rvalue,
                });
            }
            Statement::ZeroInit {
                place: Place::Local(destination),
                ..
            } if *destination == local => return Err(()),
            Statement::Assign { .. } | Statement::ZeroInit { .. } | Statement::Store { .. } => {}
        }
    }
    Ok(definition)
}

#[allow(clippy::too_many_arguments)]
fn affine_local(
    function: &MirFunction,
    doms: &DominatorTree,
    block: BasicBlockId,
    local: LocalId,
    variables: &[LocalId],
    statements: &[Statement],
    use_index: usize,
    visiting: &mut HashSet<LocalId>,
    depth: usize,
) -> Option<AffineExpr> {
    if variables.contains(&local) {
        return Some(AffineExpr::term(local, 1));
    }
    if depth > 16 || !visiting.insert(local) {
        return None;
    }
    let result = match unique_local_definition(statements, local) {
        Ok(Some(definition)) if definition.statement_index < use_index => affine_rvalue(
            function,
            doms,
            block,
            definition.rvalue,
            variables,
            statements,
            definition.statement_index,
            visiting,
            depth + 1,
        ),
        Ok(Some(_)) | Err(()) => None,
        Ok(None) => dominating_const_local(function, doms, block, use_index, local)
            .map(|value| AffineExpr::constant(i64::from(value))),
    };
    visiting.remove(&local);
    result
}

#[allow(clippy::too_many_arguments)]
fn affine_rvalue(
    function: &MirFunction,
    doms: &DominatorTree,
    block: BasicBlockId,
    rvalue: &Rvalue,
    variables: &[LocalId],
    statements: &[Statement],
    use_index: usize,
    visiting: &mut HashSet<LocalId>,
    depth: usize,
) -> Option<AffineExpr> {
    match rvalue {
        Rvalue::Use(operand) => affine_operand(
            function, doms, block, operand, variables, statements, use_index, visiting, depth,
        ),
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => Some(
            affine_operand(
                function, doms, block, lhs, variables, statements, use_index, visiting, depth,
            )?
            .add(affine_operand(
                function, doms, block, rhs, variables, statements, use_index, visiting, depth,
            )?),
        ),
        Rvalue::Binary {
            op: MirBinaryOp::Sub,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => Some(
            affine_operand(
                function, doms, block, lhs, variables, statements, use_index, visiting, depth,
            )?
            .sub(affine_operand(
                function, doms, block, rhs, variables, statements, use_index, visiting, depth,
            )?),
        ),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn affine_operand(
    function: &MirFunction,
    doms: &DominatorTree,
    block: BasicBlockId,
    operand: &Operand,
    variables: &[LocalId],
    statements: &[Statement],
    use_index: usize,
    visiting: &mut HashSet<LocalId>,
    depth: usize,
) -> Option<AffineExpr> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(AffineExpr::constant(i64::from(*value))),
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => affine_local(
                function, doms, block, *local, variables, statements, use_index, visiting, depth,
            ),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => None,
    }
}

fn dominating_const_local(
    function: &MirFunction,
    doms: &DominatorTree,
    use_block: BasicBlockId,
    use_index: usize,
    local: LocalId,
) -> Option<i32> {
    let mut definition = None;
    for (block_id, block) in function.blocks.iter() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            match statement {
                Statement::Assign {
                    place: Place::Local(destination),
                    rvalue,
                } if *destination == local => {
                    let Rvalue::Use(Operand::Const(ConstValue::I32(value))) = rvalue else {
                        return None;
                    };
                    if definition
                        .replace((block_id, statement_index, *value))
                        .is_some()
                    {
                        return None;
                    }
                }
                Statement::ZeroInit {
                    place: Place::Local(destination),
                    ..
                } if *destination == local => return None,
                Statement::Assign { .. } | Statement::ZeroInit { .. } | Statement::Store { .. } => {
                }
            }
        }
        if matches!(
            block.terminator,
            Terminator::Call {
                destination: Some(Place::Local(destination)),
                ..
            } if destination == local
        ) {
            return None;
        }
    }
    let (definition_block, definition_index, value) = definition?;
    if definition_block == use_block {
        return (definition_index < use_index).then_some(value);
    }
    doms.dominates(definition_block, use_block).then_some(value)
}

#[allow(clippy::too_many_arguments)]
fn exact_symmetric_pad(
    row: &AffineExpr,
    row_induction: LocalId,
    kr: LocalId,
    column: &AffineExpr,
    column_induction: LocalId,
    kc: LocalId,
    extent: i32,
) -> Option<i32> {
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
    let pad = row.constant_value().checked_neg()?;
    let pad = i32::try_from(pad).ok()?;
    if pad <= 0 || pad.checked_mul(2)?.checked_add(1)? != extent {
        return None;
    }
    Some(pad)
}

fn bound_is_stable_in_loop(
    function: &MirFunction,
    alias: &AliasFacts,
    natural_loop: &NaturalLoop,
    bound: &Operand,
) -> bool {
    let place = match bound {
        Operand::Const(ConstValue::I32(_)) => return true,
        Operand::Copy(place) => place.as_ref(),
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => return false,
    };
    let Some(key) = alias.precise_place_key(place) else {
        return false;
    };
    natural_loop.blocks.iter().all(|block_id| {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        !matches!(block.terminator, Terminator::Call { .. })
            && block
                .statements
                .iter()
                .all(|statement| !statement_may_write_key(alias, &key, statement))
    })
}

fn statement_may_write_key(alias: &AliasFacts, key: &MemoryKey, statement: &Statement) -> bool {
    match statement {
        Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => {
            alias.key_may_alias_place(key, place)
        }
        Statement::Store { address, .. } => alias.key_may_alias_address(key, address),
    }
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
    match rvalue {
        Rvalue::Use(operand) => operand_is_scalar(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_scalar(arg),
        Rvalue::Binary { lhs, rhs, .. } => operand_is_scalar(lhs) && operand_is_scalar(rhs),
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_scalar(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => !matches!(place.as_ref(), Place::Deref(_) | Place::Index { .. }),
        Operand::Move(_) => false,
    }
}

fn local_defined_in_loop(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    local: LocalId,
) -> bool {
    natural_loop.blocks.iter().any(|block_id| {
        function.blocks.get(*block_id).is_some_and(|block| {
            block.statements.iter().any(|statement| {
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
            }) || matches!(
                block.terminator,
                Terminator::Call {
                    destination: Some(Place::Local(destination)),
                    ..
                } if destination == local
            )
        })
    })
}

fn local_def_count(function: &MirFunction, local: LocalId) -> usize {
    function
        .blocks
        .iter()
        .map(|(_, block)| {
            block
                .statements
                .iter()
                .filter(|statement| {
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
                })
                .count()
                + usize::from(matches!(
                    block.terminator,
                    Terminator::Call {
                        destination: Some(Place::Local(destination)),
                        ..
                    } if destination == local
                ))
        })
        .sum()
}

fn local_use_count(function: &MirFunction, local: LocalId) -> usize {
    function
        .blocks
        .iter()
        .map(|(_, block)| {
            let mut uses = 0;
            for statement in &block.statements {
                visit_statement_use_locals(statement, &mut |used| {
                    uses += usize::from(used == local);
                });
            }
            visit_terminator_use_locals(&block.terminator, &mut |used| {
                uses += usize::from(used == local);
            });
            uses
        })
        .sum()
}

fn loop_blocks(natural_loop: &NaturalLoop) -> HashSet<BasicBlockId> {
    natural_loop.blocks.iter().copied().collect()
}

fn plain_backedge(function: &MirFunction, natural_loop: &NaturalLoop) -> bool {
    matches!(
        function.blocks.get(natural_loop.latch).map(|block| &block.terminator),
        Some(Terminator::Goto(target)) if *target == natural_loop.header
    )
}

fn assigned_const(statement: &Statement) -> Option<(LocalId, i32)> {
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
    copied_local(lhs)
        .zip(const_i32_operand(rhs))
        .or_else(|| copied_local(rhs).zip(const_i32_operand(lhs)))
        .map(|(base, amount)| (*destination, base, amount))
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

fn const_i32_operand(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn push_i32_temp(function: &mut MirFunction, name: &str) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
    let kr_header = clone_block(function, candidate.kr_header)?;
    let mut kc_preheader = clone_block(function, candidate.kc_preheader)?;
    let kc_header = clone_block(function, candidate.kc_header)?;
    let mac = clone_block(function, candidate.mac)?;
    let kc_latch = clone_block(function, candidate.kc_latch)?;
    let kr_latch = clone_block(function, candidate.kr_latch)?;

    let condition = push_i32_temp(function, &candidate.marker_name);
    let upper = push_i32_temp(function, ".stencil.interior.upper");
    let scratch = push_i32_temp(function, ".stencil.interior.scratch");

    // LICM may have moved row-only guard comparisons into the kc preheader.
    // Their unique-use proof above makes them dead on the branch-free copy.
    kc_preheader.statements.retain(|statement| {
        !statement_defined_local(statement)
            .is_some_and(|local| candidate.skipped_guard_locals.contains(&local))
    });

    let base = function.blocks.next_id().raw();
    let id = |offset: u32| {
        base.checked_add(offset)
            .map(BasicBlockId::from_raw)
            .ok_or_else(|| CompileError::new("too many MIR blocks for stencil versioning"))
    };
    let fast_kr_header = id(0)?;
    let fast_kc_preheader = id(1)?;
    let fast_kc_header = id(2)?;
    let fast_coordinate = id(3)?;
    let fast_mac = id(4)?;
    let fast_kc_latch = id(5)?;
    let fast_kr_latch = id(6)?;
    let interior_guard = id(7)?;
    let slow_entry = id(8)?;

    let interior_statements = interior_guard_statements(&candidate, condition, upper, scratch);
    let blocks = [
        BasicBlock {
            statements: kr_header.statements,
            terminator: Terminator::SwitchBool {
                discr: loop_condition_operand(&kr_header.terminator)?,
                false_target: candidate.output_latch,
                true_target: fast_kc_preheader,
            },
        },
        BasicBlock {
            statements: kc_preheader.statements,
            terminator: Terminator::Goto(fast_kc_header),
        },
        BasicBlock {
            statements: kc_header.statements,
            terminator: Terminator::SwitchBool {
                discr: loop_condition_operand(&kc_header.terminator)?,
                false_target: fast_kr_latch,
                true_target: fast_coordinate,
            },
        },
        BasicBlock {
            statements: candidate.coordinate_prefix,
            terminator: Terminator::Goto(fast_mac),
        },
        BasicBlock {
            statements: mac.statements,
            terminator: Terminator::Goto(fast_kc_latch),
        },
        BasicBlock {
            statements: kc_latch.statements,
            terminator: Terminator::Goto(fast_kc_header),
        },
        BasicBlock {
            statements: kr_latch.statements,
            terminator: Terminator::Goto(fast_kr_header),
        },
        BasicBlock {
            statements: interior_statements,
            terminator: Terminator::SwitchBool {
                discr: copy_local(condition),
                false_target: slow_entry,
                true_target: fast_kr_header,
            },
        },
        BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Goto(candidate.kr_header),
        },
    ];
    for (offset, block) in blocks.into_iter().enumerate() {
        let pushed = function.blocks.push(block);
        if pushed != id(offset as u32)? {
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
    // The extent check must dominate `N - pad`: for K = 2*pad + 1, N >= K
    // proves the subtraction cannot underflow. Together with
    //   pad <= r,c < N-pad and 0 <= kr,kc < K
    // it implies 0 <= r+kr-pad,c+kc-pad < N. MIR i32 add/sub is wrapping, but
    // these final mathematical values are representable, so the modulo result
    // equals the proved in-range value even if an intermediate addition wraps.
    preheader.statements.push(Statement::Assign {
        place: Place::Local(condition),
        rvalue: binary_i32(
            MirBinaryOp::Ge,
            candidate.bound.clone(),
            const_i32(candidate.extent),
        ),
    });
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
        Statement::Assign {
            place: Place::Local(upper),
            rvalue: binary_i32(
                MirBinaryOp::Sub,
                candidate.bound.clone(),
                const_i32(candidate.pad),
            ),
        },
        Statement::Assign {
            place: Place::Local(condition),
            rvalue: binary_i32(
                MirBinaryOp::Ge,
                copy_local(candidate.row),
                const_i32(candidate.pad),
            ),
        },
        Statement::Assign {
            place: Place::Local(scratch),
            rvalue: binary_i32(
                MirBinaryOp::Lt,
                copy_local(candidate.row),
                copy_local(upper),
            ),
        },
        Statement::Assign {
            place: Place::Local(condition),
            rvalue: binary_i32(
                MirBinaryOp::BitAnd,
                copy_local(condition),
                copy_local(scratch),
            ),
        },
        Statement::Assign {
            place: Place::Local(scratch),
            rvalue: binary_i32(
                MirBinaryOp::Ge,
                copy_local(candidate.column),
                const_i32(candidate.pad),
            ),
        },
        Statement::Assign {
            place: Place::Local(condition),
            rvalue: binary_i32(
                MirBinaryOp::BitAnd,
                copy_local(condition),
                copy_local(scratch),
            ),
        },
        Statement::Assign {
            place: Place::Local(scratch),
            rvalue: binary_i32(
                MirBinaryOp::Lt,
                copy_local(candidate.column),
                copy_local(upper),
            ),
        },
        Statement::Assign {
            place: Place::Local(condition),
            rvalue: binary_i32(
                MirBinaryOp::BitAnd,
                copy_local(condition),
                copy_local(scratch),
            ),
        },
    ]
}

fn clone_block(function: &MirFunction, block: BasicBlockId) -> Result<BasicBlock, CompileError> {
    function
        .blocks
        .get(block)
        .cloned()
        .ok_or_else(|| CompileError::new("internal error: missing stencil block"))
}

fn statement_defined_local(statement: &Statement) -> Option<LocalId> {
    match statement {
        Statement::Assign {
            place: Place::Local(local),
            ..
        }
        | Statement::ZeroInit {
            place: Place::Local(local),
            ..
        } => Some(*local),
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => None,
    }
}

fn loop_condition_operand(terminator: &Terminator) -> Result<Operand, CompileError> {
    let Terminator::SwitchBool { discr, .. } = terminator else {
        return Err(CompileError::new(
            "internal error: stencil loop header lost its condition",
        ));
    };
    Ok(discr.clone())
}
