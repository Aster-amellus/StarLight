use crate::hir::ScalarType;
use crate::mir::core::expr::{
    bitand_i32, is_const_i32, operand_const_i32, rvalue_i32_const, rvalue_use, shl_i32,
};
use crate::mir::passes::scalar_canonicalization::{ScalarRule, ScalarRuleContext};
use crate::mir::{MirBinaryOp, Operand, Rvalue};

use super::boolean::operand_is_bool;

const RULES: &[ScalarRule] = &[
    ScalarRule::new("bitand_zero", bitand_zero),
    ScalarRule::new("bitand_self", bitand_self),
    ScalarRule::new("bitor_zero", bitor_zero),
    ScalarRule::new("bitor_self", bitor_self),
    ScalarRule::new("bitxor_zero", bitxor_zero),
    ScalarRule::new("bitxor_self", bitxor_self),
    ScalarRule::new("shift_zero", shift_zero),
    ScalarRule::new("bitand_all_ones", bitand_all_ones),
    ScalarRule::new("shl_const_chain", shl_const_chain),
    ScalarRule::new("bitand_const_chain", bitand_const_chain),
    ScalarRule::new("xor_from_or_and_not", xor_from_or_and_not),
];

pub(super) fn rules() -> &'static [ScalarRule] {
    RULES
}

fn bitand_zero(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitAnd,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    (is_const_i32(lhs, 0) || is_const_i32(rhs, 0)).then(|| rvalue_i32_const(0))
}

fn bitand_self(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitAnd,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    (lhs == rhs).then(|| rvalue_use(lhs.clone()))
}

fn bitor_zero(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitOr,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if is_const_i32(rhs, 0) {
        Some(rvalue_use(lhs.clone()))
    } else if is_const_i32(lhs, 0) {
        Some(rvalue_use(rhs.clone()))
    } else {
        None
    }
}

fn bitor_self(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitOr,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    (lhs == rhs).then(|| rvalue_use(lhs.clone()))
}

fn bitxor_zero(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitXor,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if is_const_i32(rhs, 0) {
        Some(rvalue_use(lhs.clone()))
    } else if is_const_i32(lhs, 0) {
        Some(rvalue_use(rhs.clone()))
    } else {
        None
    }
}

fn bitxor_self(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitXor,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    (lhs == rhs).then(|| rvalue_i32_const(0))
}

fn shift_zero(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Shl | MirBinaryOp::Shr,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    is_const_i32(rhs, 0).then(|| rvalue_use(lhs.clone()))
}

fn bitand_all_ones(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitAnd,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if is_const_i32(rhs, -1) {
        Some(rvalue_use(lhs.clone()))
    } else if is_const_i32(lhs, -1) {
        Some(rvalue_use(rhs.clone()))
    } else {
        None
    }
}

fn shl_const_chain(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Shl,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    let outer_shift = operand_const_i32(rhs)?;
    let Rvalue::Binary {
        op: MirBinaryOp::Shl,
        lhs: inner_lhs,
        rhs: inner_rhs,
        ty: ScalarType::I32,
    } = context.local_def(lhs)?
    else {
        return None;
    };
    let inner_shift = operand_const_i32(inner_rhs)?;
    // PERF: Collapsing the chain removes one shift, but equivalence requires
    // both original operations to be total independently. A valid combined
    // amount cannot make an out-of-range original shift legal.
    if !(0..32).contains(&inner_shift) || !(0..32).contains(&outer_shift) {
        return None;
    }
    let total = inner_shift.checked_add(outer_shift)?;
    (0..32)
        .contains(&total)
        .then(|| shl_i32(inner_lhs.clone(), total))
}

fn bitand_const_chain(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitAnd,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if let Some(mask) = operand_const_i32(rhs) {
        combine_bitand_mask(context, lhs, mask)
    } else {
        let mask = operand_const_i32(lhs)?;
        combine_bitand_mask(context, rhs, mask)
    }
}

fn combine_bitand_mask(
    context: &ScalarRuleContext,
    operand: &Operand,
    outer_mask: i32,
) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitAnd,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = context.local_def(operand)?
    else {
        return None;
    };
    if let Some(inner_mask) = operand_const_i32(rhs) {
        Some(bitand_i32(lhs.clone(), inner_mask & outer_mask))
    } else {
        let inner_mask = operand_const_i32(lhs)?;
        Some(bitand_i32(rhs.clone(), inner_mask & outer_mask))
    }
}

fn xor_from_or_and_not(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitAnd,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    xor_from_or_and_not_operands(context, lhs, rhs)
        .or_else(|| xor_from_or_and_not_operands(context, rhs, lhs))
}

fn xor_from_or_and_not_operands(
    context: &ScalarRuleContext,
    maybe_or: &Operand,
    maybe_not_and: &Operand,
) -> Option<Rvalue> {
    let (or_lhs, or_rhs) = binary_def(context, maybe_or, MirBinaryOp::BitOr)?;
    let (and_lhs, and_rhs) = not_of_binary_def(context, maybe_not_and, MirBinaryOp::BitAnd)?;
    if !same_operand_pair(or_lhs, or_rhs, and_lhs, and_rhs) {
        return None;
    }
    // PERF: MIR `Not` is logical negation, not bitwise complement. Therefore
    // `(a | b) & !(a & b) == a ^ b` is valid only under the proved invariant
    // `a,b ∈ {0,1}`; for example, `a = 2, b = 0` disproves the unrestricted
    // pattern. `operand_is_bool` accepts only constants or exact reaching
    // definitions whose operators preserve the boolean domain.
    if !operand_is_bool(context, or_lhs, 0) || !operand_is_bool(context, or_rhs, 0) {
        return None;
    }
    Some(Rvalue::Binary {
        op: MirBinaryOp::BitXor,
        lhs: or_lhs.clone(),
        rhs: or_rhs.clone(),
        ty: ScalarType::I32,
    })
}

fn binary_def<'a>(
    context: &'a ScalarRuleContext<'a>,
    operand: &Operand,
    expected: MirBinaryOp,
) -> Option<(&'a Operand, &'a Operand)> {
    let Rvalue::Binary { op, lhs, rhs, ty } = context.local_def(operand)? else {
        return None;
    };
    if *op == expected && *ty == ScalarType::I32 {
        Some((lhs, rhs))
    } else {
        None
    }
}

fn not_of_binary_def<'a>(
    context: &'a ScalarRuleContext<'a>,
    operand: &Operand,
    expected: MirBinaryOp,
) -> Option<(&'a Operand, &'a Operand)> {
    let Rvalue::Unary {
        op: crate::mir::MirUnaryOp::Not,
        arg,
        ..
    } = context.local_def(operand)?
    else {
        return None;
    };
    binary_def(context, arg, expected)
}

fn same_operand_pair(a: &Operand, b: &Operand, c: &Operand, d: &Operand) -> bool {
    (a == c && b == d) || (a == d && b == c)
}
