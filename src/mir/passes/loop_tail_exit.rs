use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::NaturalLoop;
use crate::mir::core::visit::{statement_reads_local, terminator_reads_local};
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
        FunctionPassDriver::new(self.info(), AnalysisUsage::loops()).run(
            program,
            ctx,
            |function, analyses, counters| optimize_function(function, analyses, counters),
        )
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
        if let Some(rewrite) = find_tail_exit_rewrite(function, natural_loop, &loop_blocks) {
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
}

#[derive(Debug, Clone)]
struct SkipPath {
    assigned: HashSet<LocalId>,
}

fn find_tail_exit_rewrite(
    function: &MirFunction,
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
        let Some(loop_exit) = loop_exit_for_induction(function, loop_blocks, guard.induction)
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
        if skip_path.assigned.contains(&guard.invariant) {
            continue;
        }
        if skip_path
            .assigned
            .iter()
            .any(|local| local_read_before_def_from(function, loop_exit.exit, *local))
        {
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
    skip_was_true: bool,
}

fn monotone_tail_guard(
    block: &BasicBlock,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Option<TailGuard> {
    let Terminator::SwitchBool {
        discr, true_target, ..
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
        skip_was_true: true,
    })
}

fn loop_exit_for_induction(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    induction: LocalId,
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
        if loop_blocks.contains(false_target) || !loop_blocks.contains(true_target) {
            continue;
        }
        let Some(Condition::LocalVsLocal {
            op: MirBinaryOp::Lt,
            lhs,
            ..
        }) = condition_for_discriminant(block, discr)
        else {
            continue;
        };
        if lhs == induction {
            return Some(LoopExit {
                condition: *block_id,
                exit: *false_target,
            });
        }
    }
    None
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
            }
            assigned.insert(local);
            defs.insert(local, rvalue.clone());
        }
        let Terminator::Goto(next) = block.terminator else {
            return None;
        };
        cursor = next;
    }

    (induction_updates == 1).then_some(SkipPath { assigned })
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
    let block = function
        .blocks
        .get_mut(rewrite.guard)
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
    if rewrite.skip_was_true {
        *true_target = rewrite.exit;
    } else {
        *false_target = rewrite.exit;
    }
    Ok(())
}
