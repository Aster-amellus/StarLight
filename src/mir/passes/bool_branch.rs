use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, Operand, Place,
    Rvalue, Statement, Terminator,
};

pub struct BoolBranchSimplify;

impl MirPass for BoolBranchSimplify {
    fn name(&self) -> &'static str {
        "bool-branch-simplify"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            simplify_function(function)?;
        }
        Ok(())
    }
}

fn simplify_function(function: &mut MirFunction) -> Result<(), CompileError> {
    let pred_count = predecessor_counts(function)?;
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let Some((discr, false_target, true_target)) = switch_bool(function, block_id)? else {
            continue;
        };
        if false_target == true_target {
            continue;
        }
        if !is_unique_branch(function, false_target, &pred_count)?
            || !is_unique_branch(function, true_target, &pred_count)?
        {
            continue;
        }

        let Some(false_arm) = bool_assign_arm(function, false_target)? else {
            continue;
        };
        let Some(true_arm) = bool_assign_arm(function, true_target)? else {
            continue;
        };
        if false_arm.target != true_arm.target || false_arm.local != true_arm.local {
            continue;
        }

        let Some(rvalue) = replacement_bool_rvalue(discr, false_arm.value, true_arm.value) else {
            continue;
        };
        let Some(block) = function.blocks.get_mut(block_id) else {
            return Err(CompileError::new("internal error: missing MIR block"));
        };
        block.statements.push(Statement::Assign {
            place: Place::Local(false_arm.local),
            rvalue,
        });
        block.terminator = Terminator::Goto(false_arm.target);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct BoolAssignArm {
    local: LocalId,
    value: i32,
    target: BasicBlockId,
}

fn switch_bool(
    function: &MirFunction,
    block_id: BasicBlockId,
) -> Result<Option<(Operand, BasicBlockId, BasicBlockId)>, CompileError> {
    let Some(block) = function.blocks.get(block_id) else {
        return Err(CompileError::new("internal error: missing MIR block"));
    };
    Ok(match &block.terminator {
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Some((discr.clone(), *false_target, *true_target)),
        Terminator::Goto(_)
        | Terminator::Call { .. }
        | Terminator::Return(_)
        | Terminator::Unreachable => None,
    })
}

fn is_unique_branch(
    function: &MirFunction,
    block_id: BasicBlockId,
    pred_count: &[usize],
) -> Result<bool, CompileError> {
    Ok(block_id != function.entry && pred_count[block_index(function, block_id)?] == 1)
}

fn bool_assign_arm(
    function: &MirFunction,
    block_id: BasicBlockId,
) -> Result<Option<BoolAssignArm>, CompileError> {
    let Some(block) = function.blocks.get(block_id) else {
        return Err(CompileError::new("internal error: missing MIR block"));
    };
    if block.statements.len() != 1 {
        return Ok(None);
    }
    let Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(value))),
    } = &block.statements[0]
    else {
        return Ok(None);
    };
    let Terminator::Goto(target) = block.terminator else {
        return Ok(None);
    };
    if *value == 0 || *value == 1 {
        Ok(Some(BoolAssignArm {
            local: *local,
            value: *value,
            target,
        }))
    } else {
        Ok(None)
    }
}

fn replacement_bool_rvalue(discr: Operand, false_value: i32, true_value: i32) -> Option<Rvalue> {
    match (false_value, true_value) {
        (0, 1) => Some(Rvalue::Binary {
            op: MirBinaryOp::Ne,
            lhs: discr,
            rhs: Operand::Const(ConstValue::I32(0)),
            ty: ScalarType::I32,
        }),
        (1, 0) => Some(Rvalue::Unary {
            op: crate::mir::MirUnaryOp::Not,
            arg: discr,
            ty: ScalarType::I32,
        }),
        _ => None,
    }
}

fn predecessor_counts(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut counts = vec![0; function.blocks.len()];
    for (_, block) in function.blocks.iter() {
        for successor in successors(block) {
            counts[block_index(function, successor)?] += 1;
        }
    }
    Ok(counts)
}

fn successors(block: &BasicBlock) -> Vec<BasicBlockId> {
    match &block.terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => vec![*target],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![*false_target, *true_target],
        Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

fn block_index(function: &MirFunction, block_id: BasicBlockId) -> Result<usize, CompileError> {
    let index = block_id.raw() as usize;
    if index < function.blocks.len() {
        Ok(index)
    } else {
        Err(CompileError::new(format!(
            "internal error: MIR block bb{} is out of range",
            block_id.raw()
        )))
    }
}
