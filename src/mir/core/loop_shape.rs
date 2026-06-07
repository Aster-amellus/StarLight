use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::loop_facts::loop_assigned_local_counts;
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BasicInduction {
    pub local: LocalId,
    pub step: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalLoopShape {
    pub preheader: BasicBlockId,
    pub header: BasicBlockId,
    pub latch: BasicBlockId,
    pub backedge: BasicBlockId,
}

pub fn unique_goto_preheader(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Option<BasicBlockId> {
    // Loop transforms rely on a single non-loop predecessor that falls through
    // with a plain goto; other outside entries make rewriting ambiguous.
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let outside_preds = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|pred| !loop_blocks.contains(pred))
        .collect::<Vec<_>>();
    let [preheader] = outside_preds.as_slice() else {
        return None;
    };
    let block = function.blocks.get(*preheader)?;
    matches!(block.terminator, Terminator::Goto(target) if target == natural_loop.header)
        .then_some(*preheader)
}

pub fn loop_block_set(natural_loop: &NaturalLoop) -> HashSet<BasicBlockId> {
    natural_loop.blocks.iter().copied().collect()
}

pub fn canonical_loop_shape(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Option<CanonicalLoopShape> {
    let preheader = unique_goto_preheader(function, cfg, natural_loop)?;
    let backedge = loop_backedge(function, natural_loop)?;
    Some(CanonicalLoopShape {
        preheader,
        header: natural_loop.header,
        latch: natural_loop.latch,
        backedge,
    })
}

pub fn loop_backedge(function: &MirFunction, natural_loop: &NaturalLoop) -> Option<BasicBlockId> {
    let latch = function.blocks.get(natural_loop.latch)?;
    match &latch.terminator {
        Terminator::Goto(target) if *target == natural_loop.header => Some(*target),
        Terminator::SwitchBool { false_target, .. } if *false_target == natural_loop.header => {
            Some(*false_target)
        }
        Terminator::SwitchBool { true_target, .. } if *true_target == natural_loop.header => {
            Some(*true_target)
        }
        Terminator::Goto(_)
        | Terminator::SwitchBool { .. }
        | Terminator::SwitchInt { .. }
        | Terminator::Call { .. }
        | Terminator::Return(_)
        | Terminator::Unreachable => None,
    }
}

pub fn find_latch_induction(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    allowed_steps: impl Fn(i32) -> bool,
) -> Option<BasicInduction> {
    let latch = function.blocks.get(natural_loop.latch)?;
    for (index, statement) in latch.statements.iter().enumerate() {
        if let Some(induction) =
            temp_induction(latch.statements.get(index), latch.statements.get(index + 1))
        {
            if allowed_steps(induction.step) {
                return Some(induction);
            }
        }

        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            continue;
        };
        if let Some(step) = induction_step(*local, rvalue) {
            if allowed_steps(step) {
                return Some(BasicInduction {
                    local: *local,
                    step,
                });
            }
        }
    }
    None
}

pub fn find_unique_latch_induction(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    allowed_steps: impl Fn(i32) -> bool,
) -> Result<BasicInduction, CompileError> {
    let def_counts = loop_assigned_local_counts(function, loop_blocks)?;
    let latch = function
        .blocks
        .get(natural_loop.latch)
        .ok_or_else(|| CompileError::new("missing latch"))?;

    for (index, statement) in latch.statements.iter().enumerate() {
        if let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        {
            if def_counts.get(local).copied().unwrap_or(0) == 1 {
                if let Some(step) = induction_step(*local, rvalue) {
                    if allowed_steps(step) {
                        return Ok(BasicInduction {
                            local: *local,
                            step,
                        });
                    }
                }
            }
        }

        if let Some(induction) = unique_temp_induction(
            latch.statements.get(index),
            latch.statements.get(index + 1),
            &def_counts,
        ) {
            if allowed_steps(induction.step) {
                return Ok(induction);
            }
        }
    }

    Err(CompileError::new("no matching latch induction"))
}

fn temp_induction(current: Option<&Statement>, next: Option<&Statement>) -> Option<BasicInduction> {
    let Statement::Assign {
        place: Place::Local(temp),
        rvalue,
    } = current?
    else {
        return None;
    };
    let Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Copy(place)),
    } = next?
    else {
        return None;
    };
    if !matches!(place.as_ref(), Place::Local(copy) if copy == temp) {
        return None;
    }
    let step = induction_step(*local, rvalue)?;
    Some(BasicInduction {
        local: *local,
        step,
    })
}

fn unique_temp_induction(
    current: Option<&Statement>,
    next: Option<&Statement>,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<BasicInduction> {
    let induction = temp_induction(current, next)?;
    (def_counts.get(&induction.local).copied().unwrap_or(0) == 1).then_some(induction)
}

pub fn induction_step(local: LocalId, rvalue: &Rvalue) -> Option<i32> {
    match rvalue {
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ..
        } if operand_local(lhs) == Some(local) => operand_i32(rhs),
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ..
        } if operand_local(rhs) == Some(local) => operand_i32(lhs),
        Rvalue::Binary {
            op: MirBinaryOp::Sub,
            lhs,
            rhs,
            ..
        } if operand_local(lhs) == Some(local) => operand_i32(rhs).map(i32::wrapping_neg),
        _ => None,
    }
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
