use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, MirBinaryOp, MirFunction, MirProgram, MirUnaryOp, Operand, Rvalue, Statement,
    Terminator,
};

pub struct InstSimplify;

impl MirPass for InstSimplify {
    fn name(&self) -> &'static str {
        "inst-simplify"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            simplify_function(function);
        }
        Ok(())
    }
}

fn simplify_function(function: &mut MirFunction) {
    for (_, block) in function.blocks.iter_mut() {
        simplify_block(block);
    }
}

fn simplify_block(block: &mut BasicBlock) {
    for statement in &mut block.statements {
        if let Statement::Assign { rvalue, .. } = statement {
            simplify_rvalue(rvalue);
        }
    }
    if let Terminator::Return(Some(operand)) = &mut block.terminator {
        simplify_operand(operand);
    }
}

fn simplify_rvalue(rvalue: &mut Rvalue) {
    match rvalue {
        Rvalue::Use(operand) => simplify_operand(operand),
        Rvalue::Unary { op, arg, ty } => {
            simplify_operand(arg);
            if *op == MirUnaryOp::Pos {
                *rvalue = Rvalue::Use(arg.clone());
            } else if *op == MirUnaryOp::Not {
                if let Some(value) = operand_const(arg) {
                    *rvalue =
                        Rvalue::Use(Operand::Const(ConstValue::I32(i32::from(!value.is_true()))));
                }
            } else if *ty == ScalarType::I32 {
                if let Some(value) = operand_const(arg) {
                    *rvalue = Rvalue::Use(Operand::Const(ConstValue::I32(
                        value.to_i32().wrapping_neg(),
                    )));
                }
            }
        }
        Rvalue::Binary { op, lhs, rhs, ty } => {
            simplify_operand(lhs);
            simplify_operand(rhs);
            if *ty == ScalarType::I32 {
                if let Some(replacement) = simplify_i32_binary(*op, lhs, rhs) {
                    *rvalue = replacement;
                }
            }
        }
        Rvalue::Cast { arg, from, to } => {
            simplify_operand(arg);
            if from == to {
                *rvalue = Rvalue::Use(arg.clone());
            }
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => {}
    }
}

fn simplify_operand(_operand: &mut Operand) {}

fn simplify_i32_binary(op: MirBinaryOp, lhs: &Operand, rhs: &Operand) -> Option<Rvalue> {
    match op {
        MirBinaryOp::Add => {
            if is_i32_const(rhs, 0) {
                Some(Rvalue::Use(lhs.clone()))
            } else if is_i32_const(lhs, 0) {
                Some(Rvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Sub => {
            if is_i32_const(rhs, 0) {
                Some(Rvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Mul => {
            if is_i32_const(rhs, 0) || is_i32_const(lhs, 0) {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(0))))
            } else if is_i32_const(rhs, 1) {
                Some(Rvalue::Use(lhs.clone()))
            } else if is_i32_const(lhs, 1) {
                Some(Rvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Div => {
            if is_i32_const(rhs, 1) {
                Some(Rvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Rem => {
            if is_i32_const(rhs, 1) {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(0))))
            } else {
                None
            }
        }
        MirBinaryOp::BitAnd => {
            if is_i32_const(rhs, 0) || is_i32_const(lhs, 0) {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(0))))
            } else if is_i32_const(rhs, -1) {
                Some(Rvalue::Use(lhs.clone()))
            } else if is_i32_const(lhs, -1) {
                Some(Rvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Shl | MirBinaryOp::Shr => {
            if is_i32_const(rhs, 0) {
                Some(Rvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Eq => {
            if lhs == rhs {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(1))))
            } else {
                None
            }
        }
        MirBinaryOp::Ne => {
            if lhs == rhs {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(0))))
            } else {
                None
            }
        }
        MirBinaryOp::Or
        | MirBinaryOp::And
        | MirBinaryOp::Lt
        | MirBinaryOp::Le
        | MirBinaryOp::Gt
        | MirBinaryOp::Ge => None,
    }
}

fn is_i32_const(operand: &Operand, expected: i32) -> bool {
    operand_const(operand).is_some_and(|value| value.to_i32() == expected)
}

fn operand_const(operand: &Operand) -> Option<ConstValue> {
    match operand {
        Operand::Const(value) => Some(*value),
        Operand::Copy(_) | Operand::Move(_) => None,
    }
}
