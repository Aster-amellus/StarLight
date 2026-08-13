use crate::hir::ScalarType;
use crate::mir::MirUnaryOp;
use crate::mir::analysis::range::IntRangeFact;
use crate::mir::core::expr::{
    binary_i32, const_i32, is_const_i32, operand_const_i32, rvalue_i32_const, rvalue_use,
};
use crate::mir::passes::scalar_canonicalization::{ScalarRule, ScalarRuleContext};
use crate::mir::{MirBinaryOp, Operand, Rvalue};

const RULES: &[ScalarRule] = &[
    ScalarRule::new("not_const", not_const),
    ScalarRule::new("eq_self", eq_self),
    ScalarRule::new("ne_self", ne_self),
    ScalarRule::new("range_proven_comparison", range_proven_comparison),
    ScalarRule::new("logical_and_const", logical_and_const),
    ScalarRule::new("logical_or_const", logical_or_const),
    ScalarRule::new("bitand_bool_one", bitand_bool_one),
    ScalarRule::new("bitor_bool_one", bitor_bool_one),
    ScalarRule::new("bool_ne_zero", bool_ne_zero),
];

pub(super) fn rules() -> &'static [ScalarRule] {
    RULES
}

fn not_const(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Unary {
        op: MirUnaryOp::Not,
        arg: Operand::Const(value),
        ..
    } = rvalue
    else {
        return None;
    };
    Some(rvalue_i32_const(i32::from(!value.is_true())))
}

fn eq_self(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Eq,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    (lhs == rhs).then(|| rvalue_i32_const(1))
}

fn ne_self(_context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Ne,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    (lhs == rhs).then(|| rvalue_i32_const(0))
}

fn range_proven_comparison(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op:
            MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge,
        ty: ScalarType::I32,
        ..
    } = rvalue
    else {
        return None;
    };

    // PERF: RangeFacts is already required by this pass. Consuming its exact
    // comparison result is O(1) per candidate and removes branch chains whose
    // constants were established in a dominating predecessor (huffman-01).
    let IntRangeFact::Range { min, max } = context.range_state?.rvalue_fact(rvalue) else {
        return None;
    };
    (min == max && matches!(min, 0 | 1)).then(|| rvalue_i32_const(min))
}

fn logical_and_const(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::And,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if is_const_i32(lhs, 0) || is_const_i32(rhs, 0) {
        Some(rvalue_i32_const(0))
    } else if is_const_i32(rhs, 1) {
        Some(bool_norm_rvalue(context, lhs))
    } else if is_const_i32(lhs, 1) {
        Some(bool_norm_rvalue(context, rhs))
    } else {
        None
    }
}

fn logical_or_const(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Or,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if is_const_i32(lhs, 1) || is_const_i32(rhs, 1) {
        Some(rvalue_i32_const(1))
    } else if is_const_i32(rhs, 0) {
        Some(bool_norm_rvalue(context, lhs))
    } else if is_const_i32(lhs, 0) {
        Some(bool_norm_rvalue(context, rhs))
    } else {
        None
    }
}

fn bitand_bool_one(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitAnd,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if is_const_i32(rhs, 1) && context.proves_boolean(lhs) {
        Some(rvalue_use(lhs.clone()))
    } else if is_const_i32(lhs, 1) && context.proves_boolean(rhs) {
        Some(rvalue_use(rhs.clone()))
    } else {
        None
    }
}

fn bitor_bool_one(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::BitOr,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    ((is_const_i32(rhs, 1) && context.proves_boolean(lhs))
        || (is_const_i32(lhs, 1) && context.proves_boolean(rhs)))
    .then(|| rvalue_i32_const(1))
}

fn bool_ne_zero(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let Rvalue::Binary {
        op: MirBinaryOp::Ne,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if is_const_i32(rhs, 0) && context.proves_boolean(lhs) {
        Some(rvalue_use(lhs.clone()))
    } else if is_const_i32(lhs, 0) && context.proves_boolean(rhs) {
        Some(rvalue_use(rhs.clone()))
    } else {
        None
    }
}

fn bool_norm_rvalue(context: &ScalarRuleContext, operand: &Operand) -> Rvalue {
    if let Some(value) = operand_const_i32(operand) {
        return rvalue_i32_const(i32::from(value != 0));
    }
    if context.proves_boolean(operand) {
        return rvalue_use(operand.clone());
    }
    binary_i32(MirBinaryOp::Ne, operand.clone(), const_i32(0))
}
