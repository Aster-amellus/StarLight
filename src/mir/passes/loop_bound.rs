use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::Cfg;
use crate::mir::analysis::use_def::{MirLocation, UseDef};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, Operand, Place,
    Rvalue, Statement, Terminator,
};

pub struct LoopEarlyExitBound;

#[derive(Debug, Clone, Copy)]
struct BoundCandidate {
    guard: BasicBlockId,
    exit: BasicBlockId,
}

impl MirPass for LoopEarlyExitBound {
    fn name(&self) -> &'static str {
        "loop-early-exit-bound"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            optimize_function(function)?;
        }
        Ok(())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut changed = 0usize;
        for function in &mut program.functions {
            changed += optimize_function(function)?;
        }
        if changed > 0 {
            ctx.stats.inc(self.name(), "bounds_tightened", changed);
            Ok(PreservedAnalyses::None)
        } else {
            Ok(PreservedAnalyses::All)
        }
    }
}

fn optimize_function(function: &mut MirFunction) -> Result<usize, CompileError> {
    let mut changed = 0usize;
    loop {
        let cfg = Cfg::new(function);
        let use_def = UseDef::new(function);
        let Some(candidate) = find_candidate(function, &cfg, &use_def) else {
            return Ok(changed);
        };
        apply_candidate(function, candidate)?;
        changed += 1;
    }
}

fn find_candidate(function: &MirFunction, cfg: &Cfg, use_def: &UseDef) -> Option<BoundCandidate> {
    for (header, header_block) in function.blocks.iter() {
        let Terminator::SwitchBool {
            discr,
            false_target: exit,
            true_target: guard,
        } = &header_block.terminator
        else {
            continue;
        };
        let Some(bound_cmp) = operand_local(discr) else {
            continue;
        };
        let Some((induction, _bound)) = loop_bound_compare(header_block, bound_cmp) else {
            continue;
        };

        let guard_block = function.blocks.get(*guard)?;
        if !has_exact_predecessor(cfg, *guard, header) {
            continue;
        }
        let Terminator::SwitchBool {
            discr,
            false_target: body,
            true_target: skip,
        } = &guard_block.terminator
        else {
            continue;
        };
        let Some(guard_cmp) = operand_local(discr) else {
            continue;
        };
        let Some(outer) = triangular_guard_compare(guard_block, guard_cmp, induction) else {
            continue;
        };

        if !has_exact_predecessor(cfg, *body, *guard)
            || !has_exact_predecessor(cfg, *skip, *guard)
            || !block_ends_with_induction_increment(function, *body, induction, header)
            || !skip_block_is_induction_increment(function, *skip, induction, header)
            || local_has_uses_outside(use_def, induction, &[header, *guard, *body, *skip])
            || local_has_defs_inside(use_def, outer, &[header, *guard, *body, *skip])
        {
            continue;
        }

        return Some(BoundCandidate {
            guard: *guard,
            exit: *exit,
        });
    }
    None
}

fn apply_candidate(
    function: &mut MirFunction,
    candidate: BoundCandidate,
) -> Result<(), CompileError> {
    let Some(guard) = function.blocks.get_mut(candidate.guard) else {
        return Err(CompileError::new(
            "internal error: invalid triangular loop guard",
        ));
    };
    let Terminator::SwitchBool { true_target, .. } = &mut guard.terminator else {
        return Err(CompileError::new(
            "internal error: triangular loop guard was not a branch",
        ));
    };
    *true_target = candidate.exit;
    Ok(())
}

fn loop_bound_compare(block: &BasicBlock, local: LocalId) -> Option<(LocalId, Operand)> {
    let (op, lhs, rhs) = local_i32_binary_assign(block, local)?;
    if op != MirBinaryOp::Lt {
        return None;
    }
    let induction = operand_local(lhs)?;
    Some((induction, rhs.clone()))
}

fn triangular_guard_compare(
    block: &BasicBlock,
    local: LocalId,
    induction: LocalId,
) -> Option<LocalId> {
    let (op, lhs, rhs) = local_i32_binary_assign(block, local)?;
    if op != MirBinaryOp::Lt || operand_local(rhs)? != induction {
        return None;
    }
    operand_local(lhs)
}

fn local_i32_binary_assign(
    block: &BasicBlock,
    local: LocalId,
) -> Option<(MirBinaryOp, &Operand, &Operand)> {
    let mut current = local;
    for _ in 0..4 {
        let statement = local_assign(block, current)?;
        match statement {
            Statement::Assign {
                rvalue:
                    Rvalue::Binary {
                        op,
                        lhs,
                        rhs,
                        ty: ScalarType::I32,
                    },
                ..
            } => return Some((*op, lhs, rhs)),
            Statement::Assign {
                rvalue: Rvalue::Use(operand),
                ..
            } => current = operand_local(operand)?,
            Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {
                return None;
            }
        }
    }
    None
}

fn local_assign(block: &BasicBlock, local: LocalId) -> Option<&Statement> {
    block.statements.iter().rev().find(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(dst),
                ..
            } if *dst == local
        )
    })
}

fn block_ends_with_induction_increment(
    function: &MirFunction,
    block: BasicBlockId,
    induction: LocalId,
    header: BasicBlockId,
) -> bool {
    let Some(block) = function.blocks.get(block) else {
        return false;
    };
    goto_reaches_header(function, &block.terminator, header)
        && increment_suffix_len(block, induction).is_some()
        && block_writes_local_once(block, induction)
}

fn skip_block_is_induction_increment(
    function: &MirFunction,
    block: BasicBlockId,
    induction: LocalId,
    header: BasicBlockId,
) -> bool {
    let Some(block) = function.blocks.get(block) else {
        return false;
    };
    goto_reaches_header(function, &block.terminator, header)
        && increment_suffix_len(block, induction)
            .is_some_and(|suffix_len| suffix_len == block.statements.len())
}

fn goto_reaches_header(
    function: &MirFunction,
    terminator: &Terminator,
    header: BasicBlockId,
) -> bool {
    let Terminator::Goto(target) = terminator else {
        return false;
    };
    if *target == header {
        return true;
    }
    function.blocks.get(*target).is_some_and(|block| {
        block.statements.is_empty()
            && matches!(block.terminator, Terminator::Goto(next) if next == header)
    })
}

fn increment_suffix_len(block: &BasicBlock, induction: LocalId) -> Option<usize> {
    let statements = &block.statements;
    let last = statements.last()?;
    if direct_increment(last, induction) {
        return Some(1);
    }

    let [.., penultimate, last] = statements.as_slice() else {
        return None;
    };
    let tmp = temp_increment_local(penultimate, induction)?;
    copy_assign_to_local(last, induction, tmp).then_some(2)
}

fn direct_increment(statement: &Statement, induction: LocalId) -> bool {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return false;
    };
    *dst == induction && is_local_plus_one(lhs, rhs, induction)
}

fn temp_increment_local(statement: &Statement, induction: LocalId) -> Option<LocalId> {
    let Statement::Assign {
        place: Place::Local(dst),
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
    is_local_plus_one(lhs, rhs, induction).then_some(*dst)
}

fn copy_assign_to_local(statement: &Statement, dst: LocalId, src: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(actual_dst),
            rvalue: Rvalue::Use(operand),
        } if *actual_dst == dst && operand_local(operand) == Some(src)
    )
}

fn is_local_plus_one(lhs: &Operand, rhs: &Operand, local: LocalId) -> bool {
    (operand_local(lhs) == Some(local) && operand_i32(rhs) == Some(1))
        || (operand_local(rhs) == Some(local) && operand_i32(lhs) == Some(1))
}

fn block_writes_local_once(block: &BasicBlock, local: LocalId) -> bool {
    block
        .statements
        .iter()
        .filter(|statement| statement_writes_local(statement, local))
        .count()
        == 1
}

fn statement_writes_local(statement: &Statement, local: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(dst),
            ..
        } if *dst == local
    )
}

fn local_has_uses_outside(use_def: &UseDef, local: LocalId, allowed: &[BasicBlockId]) -> bool {
    let allowed = allowed.iter().copied().collect::<HashSet<_>>();
    use_def.local(local).is_some_and(|facts| {
        facts
            .uses
            .iter()
            .any(|location| !allowed.contains(&location_block(*location)))
    })
}

fn local_has_defs_inside(use_def: &UseDef, local: LocalId, blocks: &[BasicBlockId]) -> bool {
    let blocks = blocks.iter().copied().collect::<HashSet<_>>();
    use_def.local(local).is_some_and(|facts| {
        facts
            .defs
            .iter()
            .any(|location| blocks.contains(&location_block(*location)))
    })
}

fn location_block(location: MirLocation) -> BasicBlockId {
    match location {
        MirLocation::Statement { block, .. } | MirLocation::Terminator { block } => block,
    }
}

fn has_exact_predecessor(cfg: &Cfg, block: BasicBlockId, predecessor: BasicBlockId) -> bool {
    cfg.predecessors(block) == [predecessor]
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(_) => None,
    }
}

fn operand_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}
