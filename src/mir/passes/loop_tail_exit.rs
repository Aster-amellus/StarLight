use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::alias::AliasFacts;
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::expr::{copied_local as operand_local, operand_const_i32 as operand_i32};
use crate::mir::core::loop_facts::LoopExitFacts;
use crate::mir::core::visit::{LocalAccessCounts, reaching_local_rvalue};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, Operand, Place,
    Rvalue, Statement, Terminator,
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
    let mut exit_facts = None;
    let local_counts = LocalAccessCounts::analyze(function);
    let tail_analyses = TailExitAnalyses {
        cfg: analyses.cfg(),
        alias: analyses.alias(),
        local_counts: &local_counts,
    };
    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
        if let Some(rewrite) = find_tail_exit_rewrite(
            function,
            &tail_analyses,
            natural_loop,
            &loop_blocks,
            &mut exit_facts,
        ) {
            apply_rewrite(function, rewrite)?;
            counters.inc("rewrites");
            return Ok(ChangeSet::cfg());
        }
    }

    Ok(ChangeSet::none())
}

#[derive(Debug, Clone, Copy)]
struct TailExitRewrite {
    guard: BasicBlockId,
    skip_was_true: bool,
    exit: BasicBlockId,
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
    induction_step: i32,
}

struct TailExitAnalyses<'a> {
    cfg: &'a Cfg,
    alias: &'a AliasFacts,
    local_counts: &'a LocalAccessCounts,
}

fn find_tail_exit_rewrite(
    function: &MirFunction,
    analyses: &TailExitAnalyses<'_>,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    exit_facts: &mut Option<LoopExitFacts>,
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
        if skip_path.assigned.iter().any(|local| {
            analyses
                .alias
                .precise_place_key(&Place::Local(*local))
                .is_none()
        }) {
            continue;
        }
        let facts = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg);
        if skip_path
            .assigned
            .iter()
            .any(|local| facts.is_live_at(loop_exit.exit, *local))
        {
            continue;
        }
        let Some(()) = strict_tail_shape(
            function,
            analyses.alias,
            analyses.local_counts,
            *block_id,
            guard,
            loop_exit,
        ) else {
            continue;
        };
        // The redirect relies on the header's `iv < bound` check dominating
        // every guard execution. A second edge into the guard would bypass
        // that range proof and could increment a wrapping induction value.
        let guard_predecessors = analyses.cfg.predecessors(*block_id);
        if guard_predecessors.len() != 1 || guard_predecessors[0] != loop_exit.condition {
            continue;
        }

        return Some(TailExitRewrite {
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
    alias: &AliasFacts,
    local_counts: &LocalAccessCounts,
    guard_id: BasicBlockId,
    guard: TailGuard,
    loop_exit: LoopExit,
) -> Option<()> {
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
    strict_local_comparison(
        header,
        header_discr,
        MirBinaryOp::Lt,
        guard.induction,
        loop_exit.bound,
        alias,
        local_counts,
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
    strict_local_comparison(
        guard_block,
        guard_discr,
        MirBinaryOp::Lt,
        guard.invariant,
        guard.induction,
        alias,
        local_counts,
    )?;

    Some(())
}

fn strict_local_comparison(
    block: &BasicBlock,
    discr: &Operand,
    expected_op: MirBinaryOp,
    expected_lhs: LocalId,
    expected_rhs: LocalId,
    alias: &AliasFacts,
    local_counts: &LocalAccessCounts,
) -> Option<()> {
    let condition = operand_local(discr)?;
    let (statement_index, rvalue) =
        reaching_local_rvalue(block, condition, block.statements.len())?;
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    (condition != expected_lhs
        && condition != expected_rhs
        && *op == expected_op
        && operand_local(lhs) == Some(expected_lhs)
        && operand_local(rhs) == Some(expected_rhs)
        && block
            .statements
            .iter()
            .enumerate()
            .all(|(index, statement)| {
                index == statement_index
                    || unobservable_pure_local_assignment(statement, alias, local_counts)
            }))
    .then_some(())
}

fn unobservable_pure_local_assignment(
    statement: &Statement,
    alias: &AliasFacts,
    local_counts: &LocalAccessCounts,
) -> bool {
    let Some((destination, _)) = pure_local_assignment(statement) else {
        return false;
    };
    local_counts.is_single_def_unused(destination)
        && alias
            .precise_place_key(&Place::Local(destination))
            .is_some()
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

    while cursor != stop {
        if !loop_blocks.contains(&cursor) || !seen.insert(cursor) {
            return None;
        }
        let block = function.blocks.get(cursor)?;
        for statement in &block.statements {
            let (local, rvalue) = pure_local_assignment(statement)?;
            if local == induction {
                let step = induction_step_from_rvalue(induction, rvalue, &defs)?;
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
        cursor = next;
    }

    if induction_updates != 1 {
        return None;
    }
    Some(SkipPath {
        assigned,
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

fn induction_step_from_rvalue<'a>(
    induction: LocalId,
    mut rvalue: &'a Rvalue,
    defs: &'a HashMap<LocalId, Rvalue>,
) -> Option<i32> {
    let mut visiting = HashSet::new();
    loop {
        if let Some(step) = direct_induction_step(induction, rvalue) {
            return Some(step);
        }
        let Rvalue::Use(Operand::Copy(place)) = rvalue else {
            return None;
        };
        let Place::Local(source) = place.as_ref() else {
            return None;
        };
        if !visiting.insert(*source) {
            return None;
        }
        rvalue = defs.get(source)?;
    }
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

fn apply_rewrite(function: &mut MirFunction, rewrite: TailExitRewrite) -> Result<(), CompileError> {
    apply_redirect(function, rewrite.guard, rewrite.skip_was_true, rewrite.exit)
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
