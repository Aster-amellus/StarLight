use super::*;

pub(super) fn simplify_rvalue(rvalue: &mut LirRvalue) -> bool {
    let Some(replacement) = simplified_rvalue(rvalue) else {
        return false;
    };
    *rvalue = replacement;
    true
}

pub(super) fn simplified_rvalue(rvalue: &LirRvalue) -> Option<LirRvalue> {
    match rvalue {
        LirRvalue::Unary {
            op: MirUnaryOp::Pos,
            arg,
            ..
        } => Some(LirRvalue::Use(arg.clone())),
        LirRvalue::Binary { op, lhs, rhs, ty } if *ty == ScalarType::I32 => {
            simplify_i32_binary(*op, lhs, rhs)
        }
        _ => None,
    }
}

pub(super) fn simplify_i32_binary(
    op: MirBinaryOp,
    lhs: &LirOperand,
    rhs: &LirOperand,
) -> Option<LirRvalue> {
    if let (Some(lhs_value), Some(rhs_value)) = (const_i32(lhs), const_i32(rhs)) {
        if let Some(value) = fold_i32_binary(op, lhs_value, rhs_value) {
            return Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(value))));
        }
    }

    match op {
        MirBinaryOp::Add => {
            if is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, 0) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Sub => {
            if is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Mul => {
            if is_const_i32(lhs, 0) || is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(0))))
            } else if is_const_i32(rhs, 1) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, 1) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Div => {
            if is_const_i32(rhs, 1) {
                Some(LirRvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Rem => {
            if is_const_i32(rhs, 1) {
                Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(0))))
            } else {
                None
            }
        }
        MirBinaryOp::BitAnd => {
            if is_const_i32(lhs, 0) || is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(0))))
            } else if is_const_i32(rhs, -1) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, -1) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::BitOr | MirBinaryOp::BitXor => {
            if is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, 0) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Shl | MirBinaryOp::Shr => {
            if is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Eq | MirBinaryOp::Le | MirBinaryOp::Ge if same_simple_operand(lhs, rhs) => {
            Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(1))))
        }
        MirBinaryOp::Ne | MirBinaryOp::Lt | MirBinaryOp::Gt if same_simple_operand(lhs, rhs) => {
            Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(0))))
        }
        MirBinaryOp::And => {
            if is_const_i32(lhs, 0) || is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(0))))
            } else if is_const_i32(rhs, 1) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, 1) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Or => {
            if is_const_i32(lhs, 1) || is_const_i32(rhs, 1) {
                Some(LirRvalue::Use(LirOperand::Const(ConstValue::I32(1))))
            } else if is_const_i32(rhs, 0) {
                Some(LirRvalue::Use(lhs.clone()))
            } else if is_const_i32(lhs, 0) {
                Some(LirRvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Eq
        | MirBinaryOp::Ne
        | MirBinaryOp::Lt
        | MirBinaryOp::Le
        | MirBinaryOp::Gt
        | MirBinaryOp::Ge => None,
    }
}

pub(super) fn fold_i32_binary(op: MirBinaryOp, lhs: i32, rhs: i32) -> Option<i32> {
    match op {
        MirBinaryOp::Or => Some(i32::from(lhs != 0 || rhs != 0)),
        MirBinaryOp::And => Some(i32::from(lhs != 0 && rhs != 0)),
        MirBinaryOp::Eq => Some(i32::from(lhs == rhs)),
        MirBinaryOp::Ne => Some(i32::from(lhs != rhs)),
        MirBinaryOp::Lt => Some(i32::from(lhs < rhs)),
        MirBinaryOp::Le => Some(i32::from(lhs <= rhs)),
        MirBinaryOp::Gt => Some(i32::from(lhs > rhs)),
        MirBinaryOp::Ge => Some(i32::from(lhs >= rhs)),
        MirBinaryOp::Add => Some(lhs.wrapping_add(rhs)),
        MirBinaryOp::Sub => Some(lhs.wrapping_sub(rhs)),
        MirBinaryOp::Mul => Some(lhs.wrapping_mul(rhs)),
        MirBinaryOp::Div => {
            if rhs == 0 || (lhs == i32::MIN && rhs == -1) {
                None
            } else {
                Some(lhs / rhs)
            }
        }
        MirBinaryOp::Rem => {
            if rhs == 0 || (lhs == i32::MIN && rhs == -1) {
                None
            } else {
                Some(lhs % rhs)
            }
        }
        MirBinaryOp::BitAnd => Some(lhs & rhs),
        MirBinaryOp::BitOr => Some(lhs | rhs),
        MirBinaryOp::BitXor => Some(lhs ^ rhs),
        MirBinaryOp::Shl => shift_amount(rhs).map(|rhs| lhs.wrapping_shl(rhs)),
        MirBinaryOp::Shr => shift_amount(rhs).map(|rhs| lhs.wrapping_shr(rhs)),
    }
}

pub(super) fn shift_amount(value: i32) -> Option<u32> {
    (0..32).contains(&value).then_some(value as u32)
}

pub(super) fn const_i32(operand: &LirOperand) -> Option<i32> {
    match operand {
        LirOperand::Const(ConstValue::I32(value)) => Some(*value),
        LirOperand::Const(ConstValue::F32(_)) | LirOperand::Copy(_) | LirOperand::Move(_) => None,
    }
}

pub(super) fn is_const_i32(operand: &LirOperand, expected: i32) -> bool {
    const_i32(operand) == Some(expected)
}

pub(super) fn same_simple_operand(lhs: &LirOperand, rhs: &LirOperand) -> bool {
    match (lhs, rhs) {
        (LirOperand::Const(_), LirOperand::Const(_)) => lhs == rhs,
        (LirOperand::Copy(lhs), LirOperand::Copy(rhs)) => {
            matches!((lhs.as_ref(), rhs.as_ref()), (LirPlace::VReg(a), LirPlace::VReg(b)) if a == b)
        }
        _ => false,
    }
}
