use crate::hir::{ConstValue, ScalarType};
use crate::mir::core::expr::{bitand_i32, shr_i32};
use crate::mir::passes::scalar_canonicalization::{ScalarRule, ScalarRuleContext};
use crate::mir::{MirBinaryOp, Operand, Rvalue};

const RULES: &[ScalarRule] = &[
    ScalarRule::new(
        "nonnegative_rem_pow2_to_bitand",
        nonnegative_rem_pow2_to_bitand,
    ),
    ScalarRule::new("nonnegative_div_pow2_to_shr", nonnegative_div_pow2_to_shr),
    ScalarRule::new("exact_div_pow2_to_shr", exact_div_pow2_to_shr),
];

pub(super) fn rules() -> &'static [ScalarRule] {
    RULES
}

fn nonnegative_rem_pow2_to_bitand(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let (lhs, divisor) = match_nonnegative_pow2_binary(context, rvalue, MirBinaryOp::Rem)?;
    Some(bitand_i32(lhs.clone(), divisor - 1))
}

fn nonnegative_div_pow2_to_shr(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let (lhs, divisor) = match_nonnegative_pow2_binary(context, rvalue, MirBinaryOp::Div)?;
    Some(shr_i32(lhs.clone(), divisor.trailing_zeros() as i32))
}

fn exact_div_pow2_to_shr(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    let (lhs, divisor) = match_pow2_binary(rvalue, MirBinaryOp::Div)?;
    let required_bits = divisor.trailing_zeros();
    if !context
        .range_state?
        .operand_has_guaranteed_low_zero_bits(lhs, required_bits)
    {
        return None;
    }
    // PERF: On a path proving `x % 2^k == 0`, signed truncation and arithmetic
    // shift are identical for both positive and negative x. This removes the
    // sign/bias/add sequence from the recurrence without adding setup work or
    // extending a live range.
    Some(shr_i32(lhs.clone(), required_bits as i32))
}

fn match_nonnegative_pow2_binary<'a>(
    context: &ScalarRuleContext,
    rvalue: &'a Rvalue,
    expected_op: MirBinaryOp,
) -> Option<(&'a Operand, i32)> {
    let (lhs, divisor) = match_pow2_binary(rvalue, expected_op)?;
    context
        .range_state?
        .operand_is_nonnegative(lhs)
        .then_some((lhs, divisor))
}

fn match_pow2_binary(rvalue: &Rvalue, expected_op: MirBinaryOp) -> Option<(&Operand, i32)> {
    let Rvalue::Binary {
        op,
        lhs,
        rhs: Operand::Const(ConstValue::I32(divisor)),
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if *op != expected_op || !is_positive_pow2(*divisor) {
        return None;
    }
    Some((lhs, *divisor))
}

fn is_positive_pow2(value: i32) -> bool {
    value > 0 && (value & (value - 1)) == 0
}
