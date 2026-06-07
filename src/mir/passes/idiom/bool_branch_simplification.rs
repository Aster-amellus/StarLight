use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::core::cfg::{block_index, predecessor_counts};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub struct BoolBranchSimplify;

impl MirPass for BoolBranchSimplify {
    fn info(&self) -> PassInfo {
        PassInfo::new("bool-branch-simplification")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut rewrites = 0usize;
        for function in &mut program.functions {
            rewrites += simplify_function(function)?;
        }
        ctx.stats.inc(self.info().name, "rewrites", rewrites);
        Ok(ChangeSet::cfg().preserved_if(rewrites != 0))
    }
}

fn simplify_function(function: &mut MirFunction) -> Result<usize, CompileError> {
    let pred_count = predecessor_counts(function)?;
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut rewrites = 0usize;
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
        rewrites += 1;
    }
    Ok(rewrites)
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
        | Terminator::SwitchInt { .. }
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
