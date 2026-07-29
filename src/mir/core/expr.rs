use std::collections::HashSet;

use crate::hir::{ConstValue, ScalarType};
use crate::mir::core::visit::statement_defines_local;
use crate::mir::{
    BasicBlock, LocalId, MirBinaryOp, MirFunction, MirUnaryOp, Operand, Place, Rvalue, Statement,
};

pub fn local_place(local: LocalId) -> Place {
    Place::Local(local)
}

pub fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(local_place(local)))
}

pub fn move_local(local: LocalId) -> Operand {
    Operand::Move(Box::new(local_place(local)))
}

pub fn const_i32(value: i32) -> Operand {
    Operand::Const(ConstValue::I32(value))
}

pub fn const_bool(value: bool) -> Operand {
    const_i32(if value { 1 } else { 0 })
}

pub fn rvalue_use(operand: Operand) -> Rvalue {
    Rvalue::Use(operand)
}

pub fn rvalue_i32_const(value: i32) -> Rvalue {
    rvalue_use(const_i32(value))
}

pub fn operand_local(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            _ => None,
        },
        Operand::Const(_) => None,
    }
}

pub fn copied_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

pub fn local_address_is_taken(function: &MirFunction, local: LocalId) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::AddressOf(place),
                    ..
                } if place_root_local(place) == Some(local)
            )
        })
    })
}

pub(crate) fn address_taken_locals(function: &MirFunction) -> HashSet<LocalId> {
    function
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.statements)
        .filter_map(|statement| match statement {
            Statement::Assign {
                rvalue: Rvalue::AddressOf(place),
                ..
            } => place_root_local(place),
            Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => None,
        })
        .collect()
}

pub fn local_is_plain_i32(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.ty == crate::mir::MirType::I32 && decl.object.is_none())
}

pub fn operand_const_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        _ => None,
    }
}

pub fn operand_const(operand: &Operand) -> Option<ConstValue> {
    match operand {
        Operand::Const(value) => Some(*value),
        Operand::Copy(_) | Operand::Move(_) => None,
    }
}

pub fn is_const_i32(operand: &Operand, expected: i32) -> bool {
    operand_const_i32(operand) == Some(expected)
}

pub fn assigned_i32_const(statement: &Statement) -> Option<(LocalId, i32)> {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(value))),
    } = statement
    else {
        return None;
    };
    Some((*local, *value))
}

pub fn assigned_copy(statement: &Statement) -> Option<(LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue: Rvalue::Use(source),
    } = statement
    else {
        return None;
    };
    Some((*destination, copied_local(source)?))
}

pub fn assigned_i32_binary(
    statement: &Statement,
    expected: MirBinaryOp,
) -> Option<(LocalId, &Operand, &Operand)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    (*op == expected).then_some((*destination, lhs, rhs))
}

pub fn assigned_i32_binary_locals(
    statement: &Statement,
) -> Option<(LocalId, MirBinaryOp, LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    Some((*destination, *op, copied_local(lhs)?, copied_local(rhs)?))
}

pub fn assigned_i32_binary_rhs_const(
    statement: &Statement,
    expected: MirBinaryOp,
) -> Option<(LocalId, &Operand, i32)> {
    let (destination, lhs, rhs) = assigned_i32_binary(statement, expected)?;
    Some((destination, lhs, operand_const_i32(rhs)?))
}

pub fn assigned_i32_unary_local(
    statement: &Statement,
    expected: MirUnaryOp,
) -> Option<(LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Unary {
                op,
                arg,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    (*op == expected).then_some((*destination, copied_local(arg)?))
}

pub fn assigned_i32_add_const(statement: &Statement) -> Option<(LocalId, LocalId, i32)> {
    let (destination, lhs, rhs) = assigned_i32_binary(statement, MirBinaryOp::Add)?;
    copied_local(lhs)
        .zip(operand_const_i32(rhs))
        .or_else(|| copied_local(rhs).zip(operand_const_i32(lhs)))
        .map(|(base, amount)| (destination, base, amount))
}

pub fn last_direct_i32_const_assignment(block: &BasicBlock, local: LocalId) -> Option<i32> {
    let statement = block
        .statements
        .iter()
        .rev()
        .find(|statement| statement_defines_local(statement, local))?;
    let (destination, value) = assigned_i32_const(statement)?;
    (destination == local).then_some(value)
}

pub fn operands_are_copied_locals(
    lhs: &Operand,
    rhs: &Operand,
    first: LocalId,
    second: LocalId,
) -> bool {
    (copied_local(lhs) == Some(first) && copied_local(rhs) == Some(second))
        || (copied_local(lhs) == Some(second) && copied_local(rhs) == Some(first))
}

pub fn is_simple_i32_operand(operand: &Operand) -> bool {
    operand_const_i32(operand).is_some() || copied_local(operand).is_some()
}

pub fn assign_local(local: LocalId, rvalue: Rvalue) -> Statement {
    Statement::Assign {
        place: Place::Local(local),
        rvalue,
    }
}

pub fn assign_copy(destination: LocalId, source: LocalId) -> Statement {
    assign_local(destination, rvalue_use(copy_local(source)))
}

pub fn assign_i32_const(destination: LocalId, value: i32) -> Statement {
    assign_local(destination, rvalue_i32_const(value))
}

pub fn assign_i32_binary(
    destination: LocalId,
    op: MirBinaryOp,
    lhs: Operand,
    rhs: Operand,
) -> Statement {
    assign_local(destination, binary_i32(op, lhs, rhs))
}

pub fn assign_i32_add_const(destination: LocalId, source: LocalId, amount: i32) -> Statement {
    assign_i32_binary(
        destination,
        MirBinaryOp::Add,
        copy_local(source),
        const_i32(amount),
    )
}

pub fn binary_i32(op: MirBinaryOp, lhs: Operand, rhs: Operand) -> Rvalue {
    Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    }
}

pub fn shl_i32(lhs: Operand, shift: i32) -> Rvalue {
    binary_i32(MirBinaryOp::Shl, lhs, const_i32(shift))
}

pub fn shr_i32(lhs: Operand, shift: i32) -> Rvalue {
    binary_i32(MirBinaryOp::Shr, lhs, const_i32(shift))
}

pub fn bitand_i32(lhs: Operand, mask: i32) -> Rvalue {
    binary_i32(MirBinaryOp::BitAnd, lhs, const_i32(mask))
}

pub fn unary_i32(op: MirUnaryOp, arg: Operand) -> Rvalue {
    Rvalue::Unary {
        op,
        arg,
        ty: ScalarType::I32,
    }
}

pub fn rvalue_const_i32(rvalue: &Rvalue) -> Option<i32> {
    match rvalue {
        Rvalue::Use(operand) => operand_const_i32(operand),
        _ => None,
    }
}

pub fn fold_unary_const(op: MirUnaryOp, value: ConstValue, ty: ScalarType) -> Option<ConstValue> {
    match (op, ty) {
        (MirUnaryOp::Pos, _) => Some(value),
        (MirUnaryOp::Neg, ScalarType::I32) => Some(ConstValue::I32(value.to_i32().wrapping_neg())),
        (MirUnaryOp::Neg, ScalarType::F32) => Some(ConstValue::F32((-value.to_f32()).to_bits())),
        (MirUnaryOp::Not, _) => Some(ConstValue::I32(i32::from(!value.is_true()))),
    }
}

pub fn fold_binary_const(
    op: MirBinaryOp,
    lhs: ConstValue,
    rhs: ConstValue,
    ty: ScalarType,
) -> Option<ConstValue> {
    let use_float = ty == ScalarType::F32;
    match op {
        MirBinaryOp::Or => Some(ConstValue::I32(i32::from(lhs.is_true() || rhs.is_true()))),
        MirBinaryOp::And => Some(ConstValue::I32(i32::from(lhs.is_true() && rhs.is_true()))),
        MirBinaryOp::Eq if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() == rhs.to_f32())))
        }
        MirBinaryOp::Ne if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() != rhs.to_f32())))
        }
        MirBinaryOp::Lt if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() < rhs.to_f32())))
        }
        MirBinaryOp::Le if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() <= rhs.to_f32())))
        }
        MirBinaryOp::Gt if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() > rhs.to_f32())))
        }
        MirBinaryOp::Ge if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() >= rhs.to_f32())))
        }
        MirBinaryOp::Add if use_float => {
            Some(ConstValue::F32((lhs.to_f32() + rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Sub if use_float => {
            Some(ConstValue::F32((lhs.to_f32() - rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Mul if use_float => {
            Some(ConstValue::F32((lhs.to_f32() * rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Div if use_float => {
            Some(ConstValue::F32((lhs.to_f32() / rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Eq => Some(ConstValue::I32(i32::from(lhs.to_i32() == rhs.to_i32()))),
        MirBinaryOp::Ne => Some(ConstValue::I32(i32::from(lhs.to_i32() != rhs.to_i32()))),
        MirBinaryOp::Lt => Some(ConstValue::I32(i32::from(lhs.to_i32() < rhs.to_i32()))),
        MirBinaryOp::Le => Some(ConstValue::I32(i32::from(lhs.to_i32() <= rhs.to_i32()))),
        MirBinaryOp::Gt => Some(ConstValue::I32(i32::from(lhs.to_i32() > rhs.to_i32()))),
        MirBinaryOp::Ge => Some(ConstValue::I32(i32::from(lhs.to_i32() >= rhs.to_i32()))),
        MirBinaryOp::Add => Some(ConstValue::I32(lhs.to_i32().wrapping_add(rhs.to_i32()))),
        MirBinaryOp::Sub => Some(ConstValue::I32(lhs.to_i32().wrapping_sub(rhs.to_i32()))),
        MirBinaryOp::Mul => Some(ConstValue::I32(lhs.to_i32().wrapping_mul(rhs.to_i32()))),
        MirBinaryOp::Div => lhs.to_i32().checked_div(rhs.to_i32()).map(ConstValue::I32),
        MirBinaryOp::Rem => lhs.to_i32().checked_rem(rhs.to_i32()).map(ConstValue::I32),
        MirBinaryOp::BitAnd => Some(ConstValue::I32(lhs.to_i32() & rhs.to_i32())),
        MirBinaryOp::BitOr => Some(ConstValue::I32(lhs.to_i32() | rhs.to_i32())),
        MirBinaryOp::BitXor => Some(ConstValue::I32(lhs.to_i32() ^ rhs.to_i32())),
        MirBinaryOp::Shl => fold_i32_shift(lhs.to_i32(), rhs.to_i32(), i32::wrapping_shl),
        MirBinaryOp::Shr => {
            fold_i32_shift(lhs.to_i32(), rhs.to_i32(), |value, shift| value >> shift)
        }
    }
}

fn fold_i32_shift(value: i32, shift: i32, op: impl FnOnce(i32, u32) -> i32) -> Option<ConstValue> {
    if !(0..32).contains(&shift) {
        return None;
    }
    Some(ConstValue::I32(op(value, shift as u32)))
}

pub fn place_root_local(place: &Place) -> Option<LocalId> {
    match place {
        Place::Local(local) | Place::Deref(local) => Some(*local),
        Place::Index { base, .. } => place_root_local(base),
        Place::Global(_) => None,
    }
}

pub fn place_contains_deref(place: &Place) -> bool {
    match place {
        Place::Deref(_) => true,
        Place::Index { base, .. } => place_contains_deref(base),
        Place::Local(_) | Place::Global(_) => false,
    }
}

pub fn place_contains_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(current) | Place::Deref(current) => *current == local,
        Place::Index { base, index, .. } => {
            place_contains_local(base, local) || operand_local(index) == Some(local)
        }
        Place::Global(_) => false,
    }
}
