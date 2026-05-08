use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirUnaryOp, Operand,
    Place, Rvalue, Statement, Terminator,
};

pub struct AbsRem2ToBitAnd;

impl MirPass for AbsRem2ToBitAnd {
    fn name(&self) -> &'static str {
        "abs-rem2-to-bitand"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            rewrite_function(function)?;
        }
        Ok(())
    }
}

fn rewrite_function(function: &mut MirFunction) -> Result<(), CompileError> {
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let Some(pattern) = find_abs_rem2_pattern(function, block_id)? else {
            continue;
        };
        let Some(block) = function.blocks.get_mut(block_id) else {
            return Err(CompileError::new("internal error: missing MIR block"));
        };
        rewrite_rem_to_bitand(block, pattern.rem_local)?;
        block.terminator = Terminator::Goto(pattern.join);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct AbsRem2Pattern {
    rem_local: LocalId,
    join: BasicBlockId,
}

fn find_abs_rem2_pattern(
    function: &MirFunction,
    block_id: BasicBlockId,
) -> Result<Option<AbsRem2Pattern>, CompileError> {
    let Some(block) = function.blocks.get(block_id) else {
        return Err(CompileError::new("internal error: missing MIR block"));
    };
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return Ok(None);
    };
    let Some(cond_local) = operand_local(discr) else {
        return Ok(None);
    };
    let Some(rem_local) = lt_zero_source(block, cond_local) else {
        return Ok(None);
    };
    let Some(value_local) = value_carrying_rem(block, rem_local) else {
        return Ok(None);
    };
    if !is_rem_by_two(block, rem_local) {
        return Ok(None);
    }
    if !is_neg_arm(function, *true_target, *false_target, value_local)? {
        return Ok(None);
    }
    Ok(Some(AbsRem2Pattern {
        rem_local,
        join: *false_target,
    }))
}

fn lt_zero_source(block: &BasicBlock, cond_local: LocalId) -> Option<LocalId> {
    block.statements.iter().find_map(|statement| {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs,
                    rhs: Operand::Const(ConstValue::I32(0)),
                    ty: ScalarType::I32,
                },
        } = statement
        else {
            return None;
        };
        if *local == cond_local {
            operand_local(lhs)
        } else {
            None
        }
    })
}

fn value_carrying_rem(block: &BasicBlock, rem_local: LocalId) -> Option<LocalId> {
    let mut value_local = rem_local;
    for statement in &block.statements {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(operand),
        } = statement
        else {
            continue;
        };
        if operand_local(operand) == Some(rem_local) {
            value_local = *local;
        }
    }
    Some(value_local)
}

fn is_rem_by_two(block: &BasicBlock, rem_local: LocalId) -> bool {
    block.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Rem,
                    rhs: Operand::Const(ConstValue::I32(2)),
                    ty: ScalarType::I32,
                    ..
                },
            } if *local == rem_local
        )
    })
}

fn is_neg_arm(
    function: &MirFunction,
    true_target: BasicBlockId,
    join: BasicBlockId,
    value_local: LocalId,
) -> Result<bool, CompileError> {
    let Some(block) = function.blocks.get(true_target) else {
        return Err(CompileError::new("internal error: missing MIR block"));
    };
    if block.terminator != Terminator::Goto(join) {
        return Ok(false);
    }
    match block.statements.as_slice() {
        [
            Statement::Assign {
                place: Place::Local(local),
                rvalue:
                    Rvalue::Unary {
                        op: MirUnaryOp::Neg,
                        arg,
                        ty: ScalarType::I32,
                    },
            },
        ] => Ok(*local == value_local && operand_local(arg) == Some(value_local)),
        [
            Statement::Assign {
                place: Place::Local(temp),
                rvalue:
                    Rvalue::Unary {
                        op: MirUnaryOp::Neg,
                        arg,
                        ty: ScalarType::I32,
                    },
            },
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(value),
            },
        ] => Ok(*local == value_local
            && operand_local(arg) == Some(value_local)
            && operand_local(value) == Some(*temp)),
        _ => Ok(false),
    }
}

fn rewrite_rem_to_bitand(block: &mut BasicBlock, rem_local: LocalId) -> Result<(), CompileError> {
    for statement in &mut block.statements {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue:
                Rvalue::Binary {
                    op,
                    rhs,
                    ty: ScalarType::I32,
                    ..
                },
        } = statement
        else {
            continue;
        };
        if *local == rem_local && *op == MirBinaryOp::Rem {
            *op = MirBinaryOp::BitAnd;
            *rhs = Operand::Const(ConstValue::I32(1));
            return Ok(());
        }
    }
    Err(CompileError::new(
        "internal error: abs-rem2 pattern lost its remainder statement",
    ))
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
