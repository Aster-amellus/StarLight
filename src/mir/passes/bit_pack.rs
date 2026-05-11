use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, LocalId, MirBinaryOp, MirFunction, MirProgram, MirUnaryOp, Operand, Place, Rvalue,
    Statement,
};

pub struct BitPackSimplify;

impl MirPass for BitPackSimplify {
    fn name(&self) -> &'static str {
        "bit-pack-simplify"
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
    let mut bool_locals = HashSet::new();
    let mut nonnegative_locals = HashSet::new();
    let mut low_zero_locals = HashSet::new();

    for statement in &mut block.statements {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            continue;
        };

        bool_locals.remove(local);
        nonnegative_locals.remove(local);
        low_zero_locals.remove(local);

        rewrite_mul2_to_shl(rvalue);
        rewrite_nonnegative_div2_to_shr(rvalue, &nonnegative_locals);
        rewrite_pack_add_to_or(rvalue, &bool_locals, &low_zero_locals);

        if rvalue_is_bool(rvalue, &bool_locals) {
            bool_locals.insert(*local);
        }
        if rvalue_is_nonnegative(rvalue, &bool_locals, &nonnegative_locals) {
            nonnegative_locals.insert(*local);
        }
        if rvalue_low_bit_zero(rvalue, &low_zero_locals) {
            low_zero_locals.insert(*local);
        }
    }
}

fn rewrite_mul2_to_shl(rvalue: &mut Rvalue) {
    let Rvalue::Binary { op, lhs, rhs, ty } = rvalue else {
        return;
    };
    if *op != MirBinaryOp::Mul || *ty != ScalarType::I32 {
        return;
    }
    if is_i32_const(rhs, 2) {
        *op = MirBinaryOp::Shl;
        *rhs = Operand::Const(ConstValue::I32(1));
    } else if is_i32_const(lhs, 2) {
        *op = MirBinaryOp::Shl;
        *lhs = rhs.clone();
        *rhs = Operand::Const(ConstValue::I32(1));
    }
}

fn rewrite_nonnegative_div2_to_shr(rvalue: &mut Rvalue, nonnegative_locals: &HashSet<LocalId>) {
    let Rvalue::Binary { op, lhs, rhs, ty } = rvalue else {
        return;
    };
    if *op == MirBinaryOp::Div
        && *ty == ScalarType::I32
        && is_i32_const(rhs, 2)
        && operand_is_nonnegative(lhs, &HashSet::new(), nonnegative_locals)
    {
        *op = MirBinaryOp::Shr;
        *rhs = Operand::Const(ConstValue::I32(1));
    }
}

fn rewrite_pack_add_to_or(
    rvalue: &mut Rvalue,
    bool_locals: &HashSet<LocalId>,
    low_zero_locals: &HashSet<LocalId>,
) {
    let Rvalue::Binary { op, lhs, rhs, ty } = rvalue else {
        return;
    };
    if *op != MirBinaryOp::Add || *ty != ScalarType::I32 {
        return;
    }
    if operand_low_bit_zero(lhs, low_zero_locals) && operand_is_bool(rhs, bool_locals) {
        *op = MirBinaryOp::BitOr;
    } else if operand_low_bit_zero(rhs, low_zero_locals) && operand_is_bool(lhs, bool_locals) {
        *op = MirBinaryOp::BitOr;
        std::mem::swap(lhs, rhs);
    }
}

fn rvalue_is_bool(rvalue: &Rvalue, bool_locals: &HashSet<LocalId>) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_bool(operand, bool_locals),
        Rvalue::Unary {
            op: MirUnaryOp::Not,
            ..
        } => true,
        Rvalue::Binary { op, lhs, rhs, .. } => {
            matches!(
                op,
                MirBinaryOp::Eq
                    | MirBinaryOp::Ne
                    | MirBinaryOp::Lt
                    | MirBinaryOp::Le
                    | MirBinaryOp::Gt
                    | MirBinaryOp::Ge
            ) || ((*op == MirBinaryOp::BitAnd) && (is_i32_const(lhs, 1) || is_i32_const(rhs, 1)))
                || (matches!(op, MirBinaryOp::BitOr | MirBinaryOp::BitXor)
                    && operand_is_bool(lhs, bool_locals)
                    && operand_is_bool(rhs, bool_locals))
        }
        Rvalue::Unary { .. } | Rvalue::Cast { .. } | Rvalue::AddressOf(_) | Rvalue::Load(_) => {
            false
        }
    }
}

fn rvalue_is_nonnegative(
    rvalue: &Rvalue,
    bool_locals: &HashSet<LocalId>,
    nonnegative_locals: &HashSet<LocalId>,
) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_nonnegative(operand, bool_locals, nonnegative_locals),
        Rvalue::Unary { .. } | Rvalue::Cast { .. } | Rvalue::AddressOf(_) | Rvalue::Load(_) => {
            false
        }
        Rvalue::Binary { op, lhs, rhs, .. } if rvalue_is_bool(rvalue, bool_locals) => {
            let _ = (op, lhs, rhs);
            true
        }
        Rvalue::Binary {
            op: MirBinaryOp::BitAnd,
            lhs,
            rhs,
            ..
        } => const_nonnegative(lhs) || const_nonnegative(rhs),
        Rvalue::Binary {
            op: MirBinaryOp::Shr,
            lhs,
            ..
        } => operand_is_nonnegative(lhs, bool_locals, nonnegative_locals),
        Rvalue::Binary {
            op: MirBinaryOp::BitOr | MirBinaryOp::BitXor,
            lhs,
            rhs,
            ..
        } => {
            operand_is_nonnegative(lhs, bool_locals, nonnegative_locals)
                && operand_is_nonnegative(rhs, bool_locals, nonnegative_locals)
        }
        Rvalue::Binary { .. } => false,
    }
}

fn rvalue_low_bit_zero(rvalue: &Rvalue, low_zero_locals: &HashSet<LocalId>) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_low_bit_zero(operand, low_zero_locals),
        Rvalue::Binary {
            op: MirBinaryOp::Shl,
            rhs,
            ty: ScalarType::I32,
            ..
        } => operand_const_i32(rhs).is_some_and(|shift| shift > 0),
        Rvalue::Binary {
            op: MirBinaryOp::BitAnd,
            lhs,
            rhs,
            ..
        } => const_low_bit_zero(lhs) || const_low_bit_zero(rhs),
        Rvalue::Binary {
            op: MirBinaryOp::BitOr,
            lhs,
            rhs,
            ..
        } => {
            operand_low_bit_zero(lhs, low_zero_locals) && operand_low_bit_zero(rhs, low_zero_locals)
        }
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => false,
    }
}

fn operand_is_bool(operand: &Operand, bool_locals: &HashSet<LocalId>) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(0 | 1)) => true,
        Operand::Const(_) => false,
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => bool_locals.contains(local),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
        },
    }
}

fn operand_is_nonnegative(
    operand: &Operand,
    bool_locals: &HashSet<LocalId>,
    nonnegative_locals: &HashSet<LocalId>,
) -> bool {
    match operand {
        Operand::Const(value) => value.to_i32() >= 0,
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => {
                bool_locals.contains(local) || nonnegative_locals.contains(local)
            }
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
        },
    }
}

fn operand_low_bit_zero(operand: &Operand, low_zero_locals: &HashSet<LocalId>) -> bool {
    match operand {
        Operand::Const(value) => value.to_i32() & 1 == 0,
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => low_zero_locals.contains(local),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
        },
    }
}

fn const_nonnegative(operand: &Operand) -> bool {
    operand_const_i32(operand).is_some_and(|value| value >= 0)
}

fn const_low_bit_zero(operand: &Operand) -> bool {
    operand_const_i32(operand).is_some_and(|value| value & 1 == 0)
}

fn is_i32_const(operand: &Operand, expected: i32) -> bool {
    operand_const_i32(operand) == Some(expected)
}

fn operand_const_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(value) => Some(value.to_i32()),
        Operand::Copy(_) | Operand::Move(_) => None,
    }
}
