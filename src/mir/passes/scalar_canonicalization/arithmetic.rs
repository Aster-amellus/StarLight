use crate::hir::{ConstValue, ScalarType};
use crate::mir::MirUnaryOp;
use crate::mir::core::expr::{is_const_i32, rvalue_i32_const, rvalue_use, shl_i32};
use crate::mir::passes::scalar_canonicalization::{ScalarRule, ScalarRuleContext};
use crate::mir::{MirBinaryOp, Operand, Rvalue};

const RULES: &[ScalarRule] = &[
    ScalarRule::new("unary_plus", unary_plus),
    ScalarRule::new("identity_cast", identity_cast),
    ScalarRule::new("neg_const", neg_const),
    ScalarRule::new("add_zero", add_zero),
    ScalarRule::new("sub_zero", sub_zero),
    ScalarRule::new("mul_one", mul_one),
    ScalarRule::new("mul_zero", mul_zero),
    ScalarRule::new("mul_pow2_to_shl", mul_pow2_to_shl),
    ScalarRule::new("div_one", div_one),
    ScalarRule::new("rem_one", rem_one),
];

pub(super) fn rules() -> &'static [ScalarRule] {
    RULES
}

fn unary_plus(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Unary {
        op: MirUnaryOp::Pos,
        arg,
        ..
    } = rvalue
    else {
        return None;
    };
    Some(rvalue_use(arg.clone()))
}

fn identity_cast(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Cast { arg, from, to } = rvalue else {
        return None;
    };
    (from == to).then(|| rvalue_use(arg.clone()))
}

fn neg_const(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Unary {
        op: MirUnaryOp::Neg,
        arg: Operand::Const(ConstValue::I32(value)),
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    Some(rvalue_i32_const(value.wrapping_neg()))
}

fn add_zero(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Add,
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

fn sub_zero(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Sub,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    is_const_i32(rhs, 0).then(|| rvalue_use(lhs.clone()))
}

fn mul_one(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Mul,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if is_const_i32(rhs, 1) {
        Some(rvalue_use(lhs.clone()))
    } else if is_const_i32(lhs, 1) {
        Some(rvalue_use(rhs.clone()))
    } else {
        None
    }
}

fn mul_zero(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Mul,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    (is_const_i32(lhs, 0) || is_const_i32(rhs, 0)).then(|| rvalue_i32_const(0))
}

fn mul_pow2_to_shl(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Mul,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if let Some(shift) = positive_power_of_two_shift(rhs) {
        Some(shl_i32(lhs.clone(), shift))
    } else {
        positive_power_of_two_shift(lhs).map(|shift| shl_i32(rhs.clone(), shift))
    }
}

fn div_one(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Div,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    is_const_i32(rhs, 1).then(|| rvalue_use(lhs.clone()))
}

fn rem_one(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Rem,
        rhs,
        ty: ScalarType::I32,
        ..
    } = rvalue
    else {
        return None;
    };
    is_const_i32(rhs, 1).then(|| rvalue_i32_const(0))
}

fn positive_power_of_two_shift(operand: &Operand) -> Option<i32> {
    let Operand::Const(ConstValue::I32(value)) = operand else {
        return None;
    };
    (*value > 1 && (*value & (*value - 1)) == 0).then_some(value.trailing_zeros() as i32)
}
