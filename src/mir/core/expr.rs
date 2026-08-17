use std::collections::HashSet;

use crate::hir::{ConstValue, ScalarType};
use crate::mir::core::visit::{
    place_address_reads_memory, reaching_local_rvalue, statement_defines_local,
};
use crate::mir::{
    BasicBlock, LocalId, MirBinaryOp, MirFunction, MirUnaryOp, Operand, Place, Rvalue, Statement,
};

pub fn local_place(local: LocalId) -> Place {
    Place::Local(local)
}

pub fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(local_place(local)))
}

pub fn const_i32(value: i32) -> Operand {
    Operand::Const(ConstValue::I32(value))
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
                } if explicitly_addressed_root_local(place) == Some(local)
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
            } => explicitly_addressed_root_local(place),
            Statement::Assign { .. }
            | Statement::Store { .. }
            | Statement::StorePointer { .. }
            | Statement::ZeroInit { .. } => None,
        })
        .collect()
}

/// Plain locals whose stored value may be changed through an unmodelled
/// indirect write. Local objects remain stable address identities even when
/// their contents are mutable, so callers that reason about scalar or pointer
/// values must distinguish them from address-taken plain storage.
pub(crate) fn address_taken_plain_locals(function: &MirFunction) -> HashSet<LocalId> {
    address_taken_locals(function)
        .into_iter()
        .filter(|local| {
            function
                .locals
                .get(*local)
                .is_some_and(|decl| decl.object.is_none())
        })
        .collect()
}

/// Returns the local object whose address is formed, if any.
///
/// `AddressOf(Deref(pointer))` computes the address already stored in
/// `pointer`; it does not expose the storage of the pointer local itself.
fn explicitly_addressed_root_local(place: &Place) -> Option<LocalId> {
    match place {
        Place::Local(local) => Some(*local),
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
            explicitly_addressed_root_local(base)
        }
        Place::Global(_) | Place::Deref(_) => None,
    }
}

pub fn local_is_plain_i32(function: &MirFunction, local: LocalId) -> bool {
    local_is_plain_scalar(function, local, ScalarType::I32)
}

pub fn local_is_plain_scalar(function: &MirFunction, local: LocalId, scalar: ScalarType) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.ty.scalar() == Some(scalar) && decl.object.is_none())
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

/// Returns whether evaluating one MIR binary operation is total under the
/// compiler's scalar execution contract.
///
/// Integer division/remainder may fail for zero and for the signed
/// `MIN / -1` overflow case. Without a range proof for the left operand, a
/// constant `-1` divisor is therefore still Unknown. Integer shifts require a
/// statically in-range amount; consumers must reject dynamic amounts rather
/// than assuming target masking semantics.
pub(crate) fn binary_operation_is_total(op: MirBinaryOp, ty: ScalarType, rhs: &Operand) -> bool {
    binary_operation_is_total_for_i32_rhs(op, ty, operand_const_i32(rhs))
}

/// Returns whether an operand can be omitted without consuming a value.
pub(crate) fn operand_evaluation_is_discardable(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => !place_address_contains_move(place),
        Operand::Move(_) => false,
    }
}

/// Returns whether computing a write target or address value can be omitted.
pub(crate) fn place_address_evaluation_is_discardable(place: &Place) -> bool {
    !place_address_reads_memory(place) && !place_address_contains_move(place)
}

fn place_address_contains_move(place: &Place) -> bool {
    match place {
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            place_address_contains_move(base)
                || matches!(index, Operand::Move(_))
                || matches!(index, Operand::Copy(place) if place_address_contains_move(place))
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => false,
    }
}

/// IR-independent core of [`binary_operation_is_total`]. SSA and LIR use the
/// same rule after extracting an immediate i32 right operand from their own
/// operand types.
pub(crate) fn binary_operation_is_total_for_i32_rhs(
    op: MirBinaryOp,
    ty: ScalarType,
    rhs_i32: Option<i32>,
) -> bool {
    match (op, ty) {
        (MirBinaryOp::Div | MirBinaryOp::Rem, ScalarType::I32) => {
            matches!(rhs_i32, Some(value) if value != 0 && value != -1)
        }
        (MirBinaryOp::Shl | MirBinaryOp::Shr, ScalarType::I32) => {
            rhs_i32.is_some_and(|amount| (0..32).contains(&amount))
        }
        (
            MirBinaryOp::Or
            | MirBinaryOp::And
            | MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge
            | MirBinaryOp::Add
            | MirBinaryOp::Sub
            | MirBinaryOp::Mul
            | MirBinaryOp::BitAnd
            | MirBinaryOp::BitOr
            | MirBinaryOp::BitXor,
            ScalarType::I32,
        ) => true,
        (
            MirBinaryOp::Or
            | MirBinaryOp::And
            | MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge
            | MirBinaryOp::Add
            | MirBinaryOp::Sub
            | MirBinaryOp::Mul
            | MirBinaryOp::Div,
            ScalarType::F32 | ScalarType::F64,
        ) => true,
        // These op/type combinations are not produced by typed HIR. Treat
        // malformed IR as Unknown instead of granting a speculative proof.
        (
            MirBinaryOp::Rem
            | MirBinaryOp::BitAnd
            | MirBinaryOp::BitOr
            | MirBinaryOp::BitXor
            | MirBinaryOp::Shl
            | MirBinaryOp::Shr,
            ScalarType::F32 | ScalarType::F64,
        ) => false,
        (_, ScalarType::CInteger(_)) => false,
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

/// One i32 comparison reached through block-local copies and boolean-zero
/// wrappers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedI32Comparison<'a> {
    pub(crate) destination: LocalId,
    pub(crate) statement_index: usize,
    pub(crate) rvalue: &'a Rvalue,
    pub(crate) inverted: bool,
    pub(crate) has_inverting_wrapper: bool,
}

/// Resolves the comparison value consumed by an operand at block end.
///
/// Definitions are followed from each exact use boundary, so a later
/// reassignment cannot be mistaken for the value consumed by a branch.
/// `accept_local` lets clients reject address-exposed or otherwise unstable
/// locals without duplicating the definition-chain parser.
pub(crate) fn resolve_i32_comparison<'a>(
    block: &'a BasicBlock,
    operand: &Operand,
    mut accept_local: impl FnMut(LocalId) -> bool,
) -> Option<ResolvedI32Comparison<'a>> {
    resolve_i32_comparison_local(
        block,
        copied_local(operand)?,
        block.statements.len(),
        &mut accept_local,
    )
}

fn resolve_i32_comparison_local<'a>(
    block: &'a BasicBlock,
    local: LocalId,
    before: usize,
    accept_local: &mut impl FnMut(LocalId) -> bool,
) -> Option<ResolvedI32Comparison<'a>> {
    if !accept_local(local) {
        return None;
    }
    let (statement_index, rvalue) = reaching_local_rvalue(block, local, before)?;
    if let Rvalue::Use(source) = rvalue {
        return resolve_i32_comparison_local(
            block,
            copied_local(source)?,
            statement_index,
            accept_local,
        );
    }
    if let Some((source, wrapper_inverts)) = i32_boolean_zero_wrapper(rvalue) {
        if let Some(mut comparison) =
            resolve_i32_comparison_local(block, source, statement_index, accept_local)
        {
            comparison.inverted ^= wrapper_inverts;
            comparison.has_inverting_wrapper |= wrapper_inverts;
            return Some(comparison);
        }
    }
    is_i32_comparison(rvalue).then_some(ResolvedI32Comparison {
        destination: local,
        statement_index,
        rvalue,
        inverted: false,
        has_inverting_wrapper: false,
    })
}

fn is_i32_comparison(rvalue: &Rvalue) -> bool {
    matches!(
        rvalue,
        Rvalue::Binary {
            op:
                MirBinaryOp::Eq
                | MirBinaryOp::Ne
                | MirBinaryOp::Lt
                | MirBinaryOp::Le
                | MirBinaryOp::Gt
                | MirBinaryOp::Ge,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if !matches!(lhs, Operand::Move(_)) && !matches!(rhs, Operand::Move(_))
    )
}

fn i32_boolean_zero_wrapper(rvalue: &Rvalue) -> Option<(LocalId, bool)> {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if !matches!(op, MirBinaryOp::Eq | MirBinaryOp::Ne) {
        return None;
    }
    let source = copied_local(lhs)
        .filter(|_| operand_const_i32(rhs) == Some(0))
        .or_else(|| copied_local(rhs).filter(|_| operand_const_i32(lhs) == Some(0)))?;
    Some((source, *op == MirBinaryOp::Eq))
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

/// Scratch locals for an exact signed division by a runtime power of two.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SignedPow2QuotientTemps {
    pub(crate) mask: LocalId,
    pub(crate) bias: LocalId,
}

/// Builds `value / (1 << shift)` with i32 truncation toward zero.
///
/// The caller must prove `1 <= shift <= 31`. `result` may alias `value`, but
/// the shift and scratch locals must be distinct from every input/output whose
/// value remains needed by the sequence.
pub(crate) fn signed_pow2_quotient_statements(
    result: LocalId,
    value: LocalId,
    shift: LocalId,
    temps: SignedPow2QuotientTemps,
) -> Option<[Statement; 6]> {
    let SignedPow2QuotientTemps { mask, bias } = temps;
    if mask == bias
        || mask == shift
        || bias == shift
        || value == mask
        || value == bias
        || value == shift
        || result == mask
        || result == bias
        || result == shift
    {
        return None;
    }

    // PERF: Six scalar ALU operations replace a signed runtime division. The
    // bias converts arithmetic-shift floor semantics to i32 truncation toward
    // zero; for the admitted shift range `value + bias` cannot overflow.
    Some([
        assign_i32_binary(mask, MirBinaryOp::Shl, const_i32(1), copy_local(shift)),
        assign_i32_binary(mask, MirBinaryOp::Sub, copy_local(mask), const_i32(1)),
        assign_i32_binary(bias, MirBinaryOp::Shr, copy_local(value), const_i32(31)),
        assign_i32_binary(
            bias,
            MirBinaryOp::BitAnd,
            copy_local(bias),
            copy_local(mask),
        ),
        assign_i32_binary(
            result,
            MirBinaryOp::Add,
            copy_local(value),
            copy_local(bias),
        ),
        assign_i32_binary(
            result,
            MirBinaryOp::Shr,
            copy_local(result),
            copy_local(shift),
        ),
    ])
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

pub fn fold_unary_const(op: MirUnaryOp, value: ConstValue, ty: ScalarType) -> Option<ConstValue> {
    match (op, ty) {
        (MirUnaryOp::Pos, _) => Some(value),
        (MirUnaryOp::Neg, ScalarType::I32) => Some(ConstValue::I32(value.to_i32().wrapping_neg())),
        (MirUnaryOp::Neg, ScalarType::CInteger(_)) => None,
        (MirUnaryOp::Neg, ScalarType::F32) => Some(ConstValue::F32((-value.to_f32()).to_bits())),
        (MirUnaryOp::Neg, ScalarType::F64) => Some(ConstValue::F64((-value.to_f64()).to_bits())),
        (MirUnaryOp::Not, _) => Some(ConstValue::I32(i32::from(!value.is_true()))),
    }
}

pub fn fold_binary_const(
    op: MirBinaryOp,
    lhs: ConstValue,
    rhs: ConstValue,
    ty: ScalarType,
) -> Option<ConstValue> {
    if matches!(ty, ScalarType::CInteger(_)) {
        return None;
    }
    let use_float = matches!(ty, ScalarType::F32 | ScalarType::F64);
    let use_f64 = ty == ScalarType::F64;
    match op {
        MirBinaryOp::Or => Some(ConstValue::I32(i32::from(lhs.is_true() || rhs.is_true()))),
        MirBinaryOp::And => Some(ConstValue::I32(i32::from(lhs.is_true() && rhs.is_true()))),
        MirBinaryOp::Eq if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f64() == rhs.to_f64())))
        }
        MirBinaryOp::Ne if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f64() != rhs.to_f64())))
        }
        MirBinaryOp::Lt if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f64() < rhs.to_f64())))
        }
        MirBinaryOp::Le if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f64() <= rhs.to_f64())))
        }
        MirBinaryOp::Gt if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f64() > rhs.to_f64())))
        }
        MirBinaryOp::Ge if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f64() >= rhs.to_f64())))
        }
        MirBinaryOp::Add if use_f64 => {
            Some(ConstValue::F64((lhs.to_f64() + rhs.to_f64()).to_bits()))
        }
        MirBinaryOp::Sub if use_f64 => {
            Some(ConstValue::F64((lhs.to_f64() - rhs.to_f64()).to_bits()))
        }
        MirBinaryOp::Mul if use_f64 => {
            Some(ConstValue::F64((lhs.to_f64() * rhs.to_f64()).to_bits()))
        }
        MirBinaryOp::Div if use_f64 => {
            Some(ConstValue::F64((lhs.to_f64() / rhs.to_f64()).to_bits()))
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
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => place_root_local(base),
        Place::Global(_) => None,
    }
}

pub fn place_contains_deref(place: &Place) -> bool {
    match place {
        Place::Deref(_) => true,
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => place_contains_deref(base),
        Place::Local(_) | Place::Global(_) => false,
    }
}

pub fn place_contains_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(current) | Place::Deref(current) => *current == local,
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            place_contains_local(base, local) || operand_local(index) == Some(local)
        }
        Place::Global(_) => false,
    }
}
