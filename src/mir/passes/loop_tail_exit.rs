use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::alias::AliasFacts;
use crate::mir::analysis::{Cfg, LoopInfo, NaturalLoop};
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

pub struct LoopTailExit;

impl MirPass for LoopTailExit {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("loop-tail-exit", "STARLIGHT_DISABLE_LOOP_TAIL_EXIT")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                alias: true,
                ..AnalysisUsage::loops()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            optimize_function(function, analyses, counters)
        })
    }
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
        if let Some(rewrite) = find_tail_exit_rewrite(
            function,
            analyses.cfg(),
            analyses.alias(),
            analyses.loops(),
            natural_loop,
            &loop_blocks,
        ) {
            let tightened_bound = rewrite.tightens_bound();
            apply_rewrite(function, rewrite)?;
            counters.inc("rewrites");
            if tightened_bound {
                counters.inc("tightened_bounds");
            }
            let mut change = ChangeSet::cfg();
            if tightened_bound {
                change = change.union(ChangeSet::locals());
            }
            return Ok(change);
        }
    }

    Ok(ChangeSet::none())
}

#[derive(Debug, Clone)]
enum TailExitRewrite {
    Redirect {
        guard: BasicBlockId,
        skip_was_true: bool,
        exit: BasicBlockId,
    },
    TightenBound(TightBoundRewrite),
}

impl TailExitRewrite {
    const fn tightens_bound(&self) -> bool {
        matches!(self, Self::TightenBound(_))
    }
}

#[derive(Debug, Clone, Copy)]
struct TightBoundRewrite {
    preheader: BasicBlockId,
    header: BasicBlockId,
    guard: BasicBlockId,
    body: BasicBlockId,
    induction: LocalId,
    invariant: LocalId,
    original_bound: LocalId,
    header_condition: LocalId,
    guard_condition: LocalId,
}

#[derive(Debug, Clone, Copy)]
struct LoopExit {
    condition: BasicBlockId,
    exit: BasicBlockId,
    bound: LocalId,
}

#[derive(Debug, Clone)]
struct SkipPath {
    assigned: HashSet<LocalId>,
    blocks: HashSet<BasicBlockId>,
    final_preheader: BasicBlockId,
    induction_step: i32,
}

#[derive(Debug, Clone, Copy)]
struct StrictTailShape {
    header_condition: LocalId,
    guard_condition: LocalId,
}

fn find_tail_exit_rewrite(
    function: &MirFunction,
    cfg: &Cfg,
    alias: &AliasFacts,
    loop_info: &LoopInfo,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Option<TailExitRewrite> {
    for block_id in &natural_loop.blocks {
        let block = function.blocks.get(*block_id)?;
        let Some(guard) = monotone_tail_guard(block, loop_blocks) else {
            continue;
        };
        if guard.induction == guard.invariant {
            continue;
        }
        let Some(loop_exit) =
            loop_exit_for_induction(function, loop_blocks, guard.induction, *block_id)
        else {
            continue;
        };
        let Some(skip_path) = analyze_skip_path(
            function,
            loop_blocks,
            guard.skip_target,
            loop_exit.condition,
            guard.induction,
        ) else {
            continue;
        };
        // With wrapping i32 arithmetic, `iv < bound` proves `iv + 1` cannot
        // wrap. Larger positive steps need a separate range proof before the
        // otherwise-empty tail may be removed.
        if skip_path.induction_step != 1 {
            continue;
        }
        if skip_path.assigned.contains(&guard.invariant)
            || skip_path.assigned.contains(&loop_exit.bound)
        {
            continue;
        }
        // The removed tail writes these locals. Direct liveness is not enough:
        // an address-taken local could be observed through a dereference or an
        // unknown call after the shortened loop.
        if skip_path
            .assigned
            .iter()
            .any(|local| alias.precise_place_key(&Place::Local(*local)).is_none())
        {
            continue;
        }
        if skip_path
            .assigned
            .iter()
            .any(|local| local_read_before_def_from(function, loop_exit.exit, *local))
        {
            continue;
        }
        let Some(strict_shape) = strict_tail_shape(function, *block_id, guard, loop_exit) else {
            continue;
        };
        // Both rewrites rely on the header's `iv < bound` check dominating
        // every guard execution. A second edge into the guard would bypass
        // that range proof: redirecting the tail could then increment a
        // wrapping induction value, while deleting the guard could create an
        // unchecked body cycle.
        let guard_predecessors = cfg.predecessors(*block_id);
        if guard_predecessors.len() != 1 || guard_predecessors[0] != loop_exit.condition {
            continue;
        }

        if let Some(rewrite) = find_tight_bound_rewrite(
            function,
            cfg,
            alias,
            loop_info,
            loop_blocks,
            &skip_path,
            *block_id,
            guard,
            loop_exit,
            strict_shape,
        ) {
            return Some(TailExitRewrite::TightenBound(rewrite));
        }

        return Some(TailExitRewrite::Redirect {
            guard: *block_id,
            skip_was_true: guard.skip_was_true,
            exit: loop_exit.exit,
        });
    }

    None
}

#[derive(Debug, Clone, Copy)]
struct TailGuard {
    induction: LocalId,
    invariant: LocalId,
    skip_target: BasicBlockId,
    body_target: BasicBlockId,
    skip_was_true: bool,
}

fn monotone_tail_guard(
    block: &BasicBlock,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Option<TailGuard> {
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    if !loop_blocks.contains(true_target) {
        return None;
    }
    let Condition::LocalVsLocal {
        op: MirBinaryOp::Lt,
        lhs,
        rhs,
    } = condition_for_discriminant(block, discr)?
    else {
        return None;
    };
    Some(TailGuard {
        induction: rhs,
        invariant: lhs,
        skip_target: *true_target,
        body_target: *false_target,
        skip_was_true: true,
    })
}

fn loop_exit_for_induction(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    induction: LocalId,
    guard: BasicBlockId,
) -> Option<LoopExit> {
    for block_id in loop_blocks {
        let block = function.blocks.get(*block_id)?;
        let Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &block.terminator
        else {
            continue;
        };
        if loop_blocks.contains(false_target)
            || !loop_blocks.contains(true_target)
            || *true_target != guard
        {
            continue;
        }
        let Some(Condition::LocalVsLocal {
            op: MirBinaryOp::Lt,
            lhs,
            rhs,
        }) = condition_for_discriminant(block, discr)
        else {
            continue;
        };
        if lhs == induction {
            return Some(LoopExit {
                condition: *block_id,
                exit: *false_target,
                bound: rhs,
            });
        }
    }
    None
}

fn strict_tail_shape(
    function: &MirFunction,
    guard_id: BasicBlockId,
    guard: TailGuard,
    loop_exit: LoopExit,
) -> Option<StrictTailShape> {
    let header = function.blocks.get(loop_exit.condition)?;
    let Terminator::SwitchBool {
        discr: header_discr,
        false_target,
        true_target,
    } = &header.terminator
    else {
        return None;
    };
    if *false_target != loop_exit.exit || *true_target != guard_id {
        return None;
    }
    let header_condition = strict_local_comparison(
        header,
        header_discr,
        MirBinaryOp::Lt,
        guard.induction,
        loop_exit.bound,
    )?;

    let guard_block = function.blocks.get(guard_id)?;
    let Terminator::SwitchBool {
        discr: guard_discr,
        false_target: body_target,
        true_target: skip_target,
    } = &guard_block.terminator
    else {
        return None;
    };
    if *body_target != guard.body_target || *skip_target != guard.skip_target {
        return None;
    }
    let guard_condition = strict_local_comparison(
        guard_block,
        guard_discr,
        MirBinaryOp::Lt,
        guard.invariant,
        guard.induction,
    )?;

    Some(StrictTailShape {
        header_condition,
        guard_condition,
    })
}

#[allow(clippy::too_many_arguments)]
fn find_tight_bound_rewrite(
    function: &MirFunction,
    cfg: &Cfg,
    alias: &AliasFacts,
    loop_info: &LoopInfo,
    loop_blocks: &HashSet<BasicBlockId>,
    skip_path: &SkipPath,
    guard_id: BasicBlockId,
    guard: TailGuard,
    loop_exit: LoopExit,
    strict_shape: StrictTailShape,
) -> Option<TightBoundRewrite> {
    let mut inner_loop = None;
    for candidate in &loop_info.loops {
        if candidate.header != loop_exit.condition
            || !candidate.blocks.contains(&guard_id)
            || !candidate.blocks.contains(&guard.body_target)
            || candidate.blocks.contains(&guard.skip_target)
        {
            continue;
        }
        if inner_loop.replace(candidate).is_some() {
            return None;
        }
    }
    let inner_loop = inner_loop?;
    let inner_blocks = inner_loop.blocks.iter().copied().collect::<HashSet<_>>();

    // The tight-bound form removes the guard comparison. Its temporary is
    // normally consumed only by the switch, but reject unusual MIR that also
    // observes the value on the body or exit path.
    if alias
        .precise_place_key(&Place::Local(strict_shape.guard_condition))
        .is_none()
        || local_read_before_def_from(function, guard.body_target, strict_shape.guard_condition)
    {
        return None;
    }

    let outside_predecessors = cfg
        .predecessors(inner_loop.header)
        .iter()
        .copied()
        .filter(|predecessor| !inner_blocks.contains(predecessor))
        .collect::<Vec<_>>();
    let entry_predecessors = outside_predecessors
        .iter()
        .copied()
        .filter(|predecessor| !skip_path.blocks.contains(predecessor))
        .collect::<Vec<_>>();
    let preheader = match entry_predecessors.as_slice() {
        [preheader] => *preheader,
        [] if outside_predecessors.contains(&skip_path.final_preheader)
            && cfg
                .predecessors(skip_path.final_preheader)
                .iter()
                .any(|predecessor| !loop_blocks.contains(predecessor)) =>
        {
            skip_path.final_preheader
        }
        [] | [_, _, ..] => return None,
    };
    if !matches!(
        function.blocks.get(preheader)?.terminator,
        Terminator::Goto(target) if target == inner_loop.header
    ) {
        return None;
    }
    if [guard.invariant, loop_exit.bound].into_iter().any(|local| {
        function.blocks.get(preheader).is_none_or(|block| {
            block
                .statements
                .iter()
                .any(|statement| statement_defines_local(statement, local))
        })
    }) {
        return None;
    }

    let mut stable_region = inner_blocks;
    stable_region.extend(skip_path.blocks.iter().copied());
    // Every path that remains within the current inner-loop invocation must
    // stay in the proved region. Exiting through the designated exit is safe
    // only when re-entry cannot bypass the new bound-selecting preheader.
    if stable_region.iter().copied().any(|block| {
        cfg.successors(block).iter().copied().any(|successor| {
            !stable_region.contains(&successor)
                && successor != loop_exit.exit
                && successor != preheader
        })
    }) || reaches_region_without_preheader(cfg, loop_exit.exit, preheader, &stable_region)
    {
        return None;
    }

    // The projected domain reads these scalar values once in the preheader.
    // Direct or indirect mutation inside the loop would otherwise make that
    // cached upper bound stale.
    if [guard.induction, guard.invariant, loop_exit.bound]
        .into_iter()
        .any(|local| {
            alias.precise_place_key(&Place::Local(local)).is_none()
                || (local != guard.induction
                    && local_defined_in_blocks(function, &stable_region, local))
        })
    {
        return None;
    }

    Some(TightBoundRewrite {
        preheader,
        header: inner_loop.header,
        guard: guard_id,
        body: guard.body_target,
        induction: guard.induction,
        invariant: guard.invariant,
        original_bound: loop_exit.bound,
        header_condition: strict_shape.header_condition,
        guard_condition: strict_shape.guard_condition,
    })
}

fn reaches_region_without_preheader(
    cfg: &Cfg,
    start: BasicBlockId,
    preheader: BasicBlockId,
    region: &HashSet<BasicBlockId>,
) -> bool {
    let mut worklist = vec![start];
    let mut seen = HashSet::new();
    while let Some(block) = worklist.pop() {
        if block == preheader || !seen.insert(block) {
            continue;
        }
        if region.contains(&block) {
            return true;
        }
        worklist.extend(cfg.successors(block).iter().copied());
    }
    false
}

fn strict_local_comparison(
    block: &BasicBlock,
    discr: &Operand,
    expected_op: MirBinaryOp,
    expected_lhs: LocalId,
    expected_rhs: LocalId,
) -> Option<LocalId> {
    let [
        Statement::Assign {
            place: Place::Local(condition),
            rvalue:
                Rvalue::Binary {
                    op,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                },
        },
    ] = block.statements.as_slice()
    else {
        return None;
    };
    (*condition != expected_lhs
        && *condition != expected_rhs
        && *op == expected_op
        && operand_local(lhs) == Some(expected_lhs)
        && operand_local(rhs) == Some(expected_rhs)
        && operand_local(discr) == Some(*condition))
    .then_some(*condition)
}

fn local_defined_in_blocks(
    function: &MirFunction,
    blocks: &HashSet<BasicBlockId>,
    local: LocalId,
) -> bool {
    blocks.iter().any(|block_id| {
        function.blocks.get(*block_id).is_none_or(|block| {
            block
                .statements
                .iter()
                .any(|statement| statement_defines_local(statement, local))
                || matches!(
                    &block.terminator,
                    Terminator::Call {
                        destination: Some(Place::Local(destination)),
                        ..
                    } if *destination == local
                )
        })
    })
}

fn analyze_skip_path(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    start: BasicBlockId,
    stop: BasicBlockId,
    induction: LocalId,
) -> Option<SkipPath> {
    let mut cursor = start;
    let mut seen = HashSet::new();
    let mut assigned = HashSet::new();
    let mut defs = HashMap::<LocalId, Rvalue>::new();
    let mut induction_updates = 0usize;
    let mut induction_step = None;
    let mut final_preheader = None;

    while cursor != stop {
        if !loop_blocks.contains(&cursor) || !seen.insert(cursor) {
            return None;
        }
        let block = function.blocks.get(cursor)?;
        for statement in &block.statements {
            let (local, rvalue) = pure_local_assignment(statement)?;
            if local == induction {
                let step = induction_step_from_rvalue(induction, rvalue, &defs, 0)?;
                if step <= 0 {
                    return None;
                }
                induction_updates += 1;
                if induction_updates != 1 {
                    return None;
                }
                induction_step = Some(step);
            }
            assigned.insert(local);
            defs.insert(local, rvalue.clone());
        }
        let Terminator::Goto(next) = block.terminator else {
            return None;
        };
        if next == stop {
            final_preheader = Some(cursor);
        }
        cursor = next;
    }

    if induction_updates != 1 {
        return None;
    }
    Some(SkipPath {
        assigned,
        blocks: seen,
        final_preheader: final_preheader?,
        induction_step: induction_step?,
    })
}

fn pure_local_assignment(statement: &Statement) -> Option<(LocalId, &Rvalue)> {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return None;
    };
    rvalue_is_skip_pure(rvalue).then_some((*local, rvalue))
}

fn rvalue_is_skip_pure(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_scalar_pure(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_scalar_pure(arg),
        // Removing the tail must not remove a possible runtime trap. The
        // current MIR has no non-zero/range proof attached to Div or Rem, so
        // keep those paths intact even when their operands are scalar.
        Rvalue::Binary {
            op: MirBinaryOp::Div | MirBinaryOp::Rem,
            ..
        } => false,
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_scalar_pure(lhs) && operand_is_scalar_pure(rhs)
        }
        // Address calculations are pure even when the resulting pointer would
        // refer to memory; loads and stores remain rejected by the surrounding
        // statement/rvalue checks.
        Rvalue::AddressOf(_) => true,
        Rvalue::Load(_) => false,
    }
}

fn operand_is_scalar_pure(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => matches!(place.as_ref(), Place::Local(_)),
        Operand::Move(_) => false,
    }
}

fn induction_step_from_rvalue(
    induction: LocalId,
    rvalue: &Rvalue,
    defs: &HashMap<LocalId, Rvalue>,
    depth: usize,
) -> Option<i32> {
    if depth > 4 {
        return None;
    }
    if let Some(step) = direct_induction_step(induction, rvalue) {
        return Some(step);
    }
    let Rvalue::Use(Operand::Copy(place)) = rvalue else {
        return None;
    };
    let Place::Local(source) = place.as_ref() else {
        return None;
    };
    induction_step_from_rvalue(induction, defs.get(source)?, defs, depth + 1)
}

fn direct_induction_step(induction: LocalId, rvalue: &Rvalue) -> Option<i32> {
    match rvalue {
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if operand_local(lhs) == Some(induction) => operand_i32(rhs),
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if operand_local(rhs) == Some(induction) => operand_i32(lhs),
        Rvalue::Binary {
            op: MirBinaryOp::Sub,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if operand_local(lhs) == Some(induction) => operand_i32(rhs).map(i32::wrapping_neg),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
enum Condition {
    LocalVsLocal {
        op: MirBinaryOp,
        lhs: LocalId,
        rhs: LocalId,
    },
}

fn condition_for_discriminant(block: &BasicBlock, discr: &Operand) -> Option<Condition> {
    let discr_local = operand_local(discr)?;
    for statement in block.statements.iter().rev() {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            continue;
        };
        if *local != discr_local {
            continue;
        }
        let Rvalue::Binary {
            op,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } = rvalue
        else {
            return None;
        };
        return Some(Condition::LocalVsLocal {
            op: *op,
            lhs: operand_local(lhs)?,
            rhs: operand_local(rhs)?,
        });
    }
    None
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

fn operand_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn local_read_before_def_from(function: &MirFunction, start: BasicBlockId, local: LocalId) -> bool {
    let mut stack = vec![start];
    let mut seen = HashSet::new();
    while let Some(block_id) = stack.pop() {
        if !seen.insert(block_id) {
            continue;
        }
        let Some(block) = function.blocks.get(block_id) else {
            return true;
        };
        let mut defined = false;
        for statement in &block.statements {
            if statement_reads_local(statement, local) {
                return true;
            }
            if statement_defines_local(statement, local) {
                defined = true;
                break;
            }
        }
        if defined {
            continue;
        }
        if terminator_reads_local(&block.terminator, local) {
            return true;
        }
        match &block.terminator {
            Terminator::Goto(target) | Terminator::Call { target, .. } => stack.push(*target),
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } => {
                stack.push(*false_target);
                stack.push(*true_target);
            }
            Terminator::SwitchInt {
                cases,
                default_target,
                ..
            } => {
                stack.push(*default_target);
                stack.extend(cases.iter().map(|case| case.target));
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }
    false
}

fn statement_defines_local(statement: &Statement, local: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(assigned),
            ..
        } | Statement::ZeroInit {
            place: Place::Local(assigned),
            ..
        } if *assigned == local
    )
}

fn apply_rewrite(function: &mut MirFunction, rewrite: TailExitRewrite) -> Result<(), CompileError> {
    match rewrite {
        TailExitRewrite::Redirect {
            guard,
            skip_was_true,
            exit,
        } => apply_redirect(function, guard, skip_was_true, exit),
        TailExitRewrite::TightenBound(rewrite) => apply_tight_bound(function, rewrite),
    }
}

fn apply_redirect(
    function: &mut MirFunction,
    guard: BasicBlockId,
    skip_was_true: bool,
    exit: BasicBlockId,
) -> Result<(), CompileError> {
    let block = function
        .blocks
        .get_mut(guard)
        .ok_or_else(|| CompileError::new("internal error: invalid loop tail guard"))?;
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &mut block.terminator
    else {
        return Err(CompileError::new(
            "internal error: loop tail guard is not a bool switch",
        ));
    };
    if skip_was_true {
        *true_target = exit;
    } else {
        *false_target = exit;
    }
    Ok(())
}

fn apply_tight_bound(
    function: &mut MirFunction,
    rewrite: TightBoundRewrite,
) -> Result<(), CompileError> {
    validate_tight_bound_capture(function, rewrite)?;

    let selected_bound = function.locals.push(LocalDecl {
        name: Some("tail_exit_selected_bound".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let loop_bound = function.locals.push(LocalDecl {
        name: Some("tail_exit_bound".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let choose_tight = function.locals.push(LocalDecl {
        name: Some("tail_exit_bound_cmp".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });

    let preheader_statements = {
        let preheader = function
            .blocks
            .get_mut(rewrite.preheader)
            .ok_or_else(|| CompileError::new("internal error: invalid loop tail preheader"))?;
        std::mem::take(&mut preheader.statements)
    };

    // PERF: project `j < bound && j <= invariant` into one counted-loop
    // condition. The one-time preheader split replaces one hot conditional
    // branch per useful iteration. `invariant + 1` is evaluated only on the
    // `invariant < bound` edge, which also proves the i32 addition cannot wrap.
    // Keep the join non-empty and move the original preheader statements into
    // it: CFG cleanup must preserve one material loop preheader so loop-reduce
    // can still derive pointer recurrences instead of rebuilding addresses in
    // every iteration.
    let mut join_statements = preheader_statements;
    join_statements.push(Statement::Assign {
        place: Place::Local(loop_bound),
        rvalue: Rvalue::Use(copy_local(selected_bound)),
    });
    let join = function.blocks.push(BasicBlock {
        statements: join_statements,
        terminator: Terminator::Goto(rewrite.header),
    });
    let tight_path = function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(selected_bound),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_local(rewrite.invariant),
                rhs: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(join),
    });
    let original_path = function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(selected_bound),
            rvalue: Rvalue::Use(copy_local(rewrite.original_bound)),
        }],
        terminator: Terminator::Goto(join),
    });

    let preheader = function
        .blocks
        .get_mut(rewrite.preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid loop tail preheader"))?;
    preheader.statements.push(Statement::Assign {
        place: Place::Local(choose_tight),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Lt,
            lhs: copy_local(rewrite.invariant),
            rhs: copy_local(rewrite.original_bound),
            ty: ScalarType::I32,
        },
    });
    preheader.terminator = Terminator::SwitchBool {
        discr: copy_local(choose_tight),
        false_target: original_path,
        true_target: tight_path,
    };

    let header = function
        .blocks
        .get_mut(rewrite.header)
        .ok_or_else(|| CompileError::new("internal error: invalid loop tail header"))?;
    let [
        Statement::Assign {
            rvalue: Rvalue::Binary { rhs, .. },
            ..
        },
    ] = header.statements.as_mut_slice()
    else {
        return Err(CompileError::new(
            "internal error: loop tail header shape changed during rewrite",
        ));
    };
    *rhs = copy_local(loop_bound);

    let guard = function
        .blocks
        .get_mut(rewrite.guard)
        .ok_or_else(|| CompileError::new("internal error: invalid loop tail guard"))?;
    guard.statements.clear();
    guard.terminator = Terminator::Goto(rewrite.body);
    Ok(())
}

fn validate_tight_bound_capture(
    function: &MirFunction,
    rewrite: TightBoundRewrite,
) -> Result<(), CompileError> {
    let preheader = function
        .blocks
        .get(rewrite.preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid loop tail preheader"))?;
    if !matches!(preheader.terminator, Terminator::Goto(target) if target == rewrite.header) {
        return Err(CompileError::new(
            "internal error: loop tail preheader changed during rewrite",
        ));
    }

    let header = function
        .blocks
        .get(rewrite.header)
        .ok_or_else(|| CompileError::new("internal error: invalid loop tail header"))?;
    let Terminator::SwitchBool { discr, .. } = &header.terminator else {
        return Err(CompileError::new(
            "internal error: loop tail header changed during rewrite",
        ));
    };
    if strict_local_comparison(
        header,
        discr,
        MirBinaryOp::Lt,
        rewrite.induction,
        rewrite.original_bound,
    ) != Some(rewrite.header_condition)
    {
        return Err(CompileError::new(
            "internal error: loop tail bound changed during rewrite",
        ));
    }

    let guard = function
        .blocks
        .get(rewrite.guard)
        .ok_or_else(|| CompileError::new("internal error: invalid loop tail guard"))?;
    let Terminator::SwitchBool {
        discr,
        false_target,
        ..
    } = &guard.terminator
    else {
        return Err(CompileError::new(
            "internal error: loop tail guard changed during rewrite",
        ));
    };
    if *false_target != rewrite.body
        || strict_local_comparison(
            guard,
            discr,
            MirBinaryOp::Lt,
            rewrite.invariant,
            rewrite.induction,
        ) != Some(rewrite.guard_condition)
    {
        return Err(CompileError::new(
            "internal error: loop tail guard changed during rewrite",
        ));
    }
    Ok(())
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}
