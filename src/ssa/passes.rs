use std::collections::BTreeMap;

use crate::hir::{ConstValue, ScalarType};
use crate::mir::{MirBinaryOp, MirUnaryOp};
use crate::ssa::{
    SsaCallDestination, SsaFunction, SsaOperand, SsaPhi, SsaPlace, SsaProgram, SsaRvalue,
    SsaStatement, SsaTerminator, SsaValueId,
};

pub fn optimize_ssa(program: &mut SsaProgram) {
    for function in &mut program.functions {
        optimize_function(function);
    }
}

fn optimize_function(function: &mut SsaFunction) {
    loop {
        let mut changed = false;
        changed |= eliminate_trivial_phis(function);
        changed |= simplify_statements(function);
        if !changed {
            break;
        }
    }
}

fn eliminate_trivial_phis(function: &mut SsaFunction) -> bool {
    let mut replacements = BTreeMap::<u32, SsaOperand>::new();
    for (_, block) in function.blocks.iter_mut() {
        let old_len = block.phis.len();
        block.phis.retain(|phi| {
            let Some(value) = trivial_phi_value(phi) else {
                return true;
            };
            replacements.insert(phi.dst.raw(), SsaOperand::Value(value));
            false
        });
        if block.phis.len() != old_len {
            continue;
        }
    }
    if replacements.is_empty() {
        return false;
    }
    rewrite_function(function, &replacements);
    true
}

fn trivial_phi_value(phi: &SsaPhi) -> Option<SsaValueId> {
    let mut value = None;
    for incoming in &phi.incomings {
        if incoming.value == phi.dst {
            continue;
        }
        match value {
            Some(value) if value != incoming.value => return None,
            Some(_) => {}
            None => value = Some(incoming.value),
        }
    }
    value
}

fn simplify_statements(function: &mut SsaFunction) -> bool {
    let mut changed = false;
    let mut replacements = BTreeMap::<u32, SsaOperand>::new();
    let phi_incomings = phi_incoming_values(function);

    for (_, block) in function.blocks.iter_mut() {
        let mut exprs = BTreeMap::<String, SsaValueId>::new();
        let mut rewritten = Vec::with_capacity(block.statements.len());
        let old_len = block.statements.len();
        for mut statement in block.statements.drain(..) {
            rewrite_statement(&mut statement, &replacements);
            match statement {
                SsaStatement::Assign { dst, mut rvalue } => {
                    rewrite_rvalue(&mut rvalue, &replacements);
                    if let Some(value) = fold_rvalue(&rvalue) {
                        let replacement = SsaOperand::Const(value);
                        if phi_incomings.contains(&dst.raw()) {
                            let folded = SsaRvalue::Use(replacement.clone());
                            replacements.insert(dst.raw(), replacement);
                            if rvalue != folded {
                                changed = true;
                            }
                            rewritten.push(SsaStatement::Assign {
                                dst,
                                rvalue: folded,
                            });
                        } else {
                            replacements.insert(dst.raw(), replacement);
                            changed = true;
                        }
                        continue;
                    }
                    if let SsaRvalue::Use(operand @ (SsaOperand::Const(_) | SsaOperand::Value(_))) =
                        &rvalue
                    {
                        if phi_incomings.contains(&dst.raw()) {
                            replacements.insert(dst.raw(), operand.clone());
                            rewritten.push(SsaStatement::Assign { dst, rvalue });
                        } else {
                            replacements.insert(dst.raw(), operand.clone());
                            changed = true;
                        }
                        continue;
                    }
                    if let Some(key) = pure_rvalue_key(&rvalue) {
                        if let Some(existing) = exprs.get(&key).copied() {
                            let replacement = SsaOperand::Value(existing);
                            replacements.insert(dst.raw(), replacement.clone());
                            changed = true;
                            if phi_incomings.contains(&dst.raw()) {
                                rewritten.push(SsaStatement::Assign {
                                    dst,
                                    rvalue: SsaRvalue::Use(replacement),
                                });
                            }
                            continue;
                        }
                        exprs.insert(key, dst);
                    }
                    rewritten.push(SsaStatement::Assign { dst, rvalue });
                }
                SsaStatement::AssignPlace { place, rvalue } => {
                    rewritten.push(SsaStatement::AssignPlace { place, rvalue });
                    exprs.clear();
                }
                SsaStatement::Store { address, value, ty } => {
                    rewritten.push(SsaStatement::Store { address, value, ty });
                    exprs.clear();
                }
                SsaStatement::ZeroInit {
                    place,
                    elements,
                    element,
                } => {
                    rewritten.push(SsaStatement::ZeroInit {
                        place,
                        elements,
                        element,
                    });
                    exprs.clear();
                }
            }
        }
        if rewritten.len() != old_len {
            changed = true;
        }
        block.statements = rewritten;
        rewrite_terminator(&mut block.terminator, &replacements);
    }

    if !replacements.is_empty() {
        changed |= eliminate_replaced_phis(function, &mut replacements);
        rewrite_function(function, &replacements);
    }
    changed
}

fn phi_incoming_values(function: &SsaFunction) -> std::collections::BTreeSet<u32> {
    let mut values = std::collections::BTreeSet::new();
    for (_, block) in function.blocks.iter() {
        for phi in &block.phis {
            for incoming in &phi.incomings {
                values.insert(incoming.value.raw());
            }
        }
    }
    values
}

fn eliminate_replaced_phis(
    function: &mut SsaFunction,
    replacements: &mut BTreeMap<u32, SsaOperand>,
) -> bool {
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        let old_len = block.phis.len();
        block.phis.retain(|phi| {
            let Some(operand) = replaced_phi_operand(phi, replacements) else {
                return true;
            };
            replacements.insert(phi.dst.raw(), operand);
            false
        });
        changed |= block.phis.len() != old_len;
    }
    changed
}

fn replaced_phi_operand(
    phi: &SsaPhi,
    replacements: &BTreeMap<u32, SsaOperand>,
) -> Option<SsaOperand> {
    let mut value = None;
    for incoming in &phi.incomings {
        let operand = replacement_operand(incoming.value, replacements)
            .unwrap_or(SsaOperand::Value(incoming.value));
        if operand == SsaOperand::Value(phi.dst) {
            continue;
        }
        match &value {
            Some(value) if value != &operand => return None,
            Some(_) => {}
            None => value = Some(operand),
        }
    }
    value
}

fn rewrite_function(function: &mut SsaFunction, replacements: &BTreeMap<u32, SsaOperand>) {
    for (_, block) in function.blocks.iter_mut() {
        for phi in &mut block.phis {
            for incoming in &mut phi.incomings {
                incoming.value = replacement_value(incoming.value, replacements);
            }
        }
        for statement in &mut block.statements {
            rewrite_statement(statement, replacements);
        }
        rewrite_terminator(&mut block.terminator, replacements);
    }
}

fn rewrite_statement(statement: &mut SsaStatement, replacements: &BTreeMap<u32, SsaOperand>) {
    match statement {
        SsaStatement::Assign { rvalue, .. } => rewrite_rvalue(rvalue, replacements),
        SsaStatement::AssignPlace { place, rvalue } => {
            rewrite_place(place, replacements);
            rewrite_rvalue(rvalue, replacements);
        }
        SsaStatement::Store { address, value, .. } => {
            rewrite_operand(address, replacements);
            rewrite_operand(value, replacements);
        }
        SsaStatement::ZeroInit { place, .. } => rewrite_place(place, replacements),
    }
}

fn rewrite_terminator(terminator: &mut SsaTerminator, replacements: &BTreeMap<u32, SsaOperand>) {
    match terminator {
        SsaTerminator::SwitchBool { discr, .. } => rewrite_operand(discr, replacements),
        SsaTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, replacements);
            }
            if let Some(SsaCallDestination::Place(place)) = destination {
                rewrite_place(place, replacements);
            }
        }
        SsaTerminator::Return(Some(value)) => rewrite_operand(value, replacements),
        SsaTerminator::Goto(_) | SsaTerminator::Return(None) | SsaTerminator::Unreachable => {}
    }
}

fn rewrite_rvalue(rvalue: &mut SsaRvalue, replacements: &BTreeMap<u32, SsaOperand>) {
    match rvalue {
        SsaRvalue::Use(operand) => rewrite_operand(operand, replacements),
        SsaRvalue::Unary { arg, .. } | SsaRvalue::Cast { arg, .. } => {
            rewrite_operand(arg, replacements);
        }
        SsaRvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, replacements);
            rewrite_operand(rhs, replacements);
        }
        SsaRvalue::AddressOf(place) | SsaRvalue::Load(place) => rewrite_place(place, replacements),
    }
}

fn rewrite_operand(operand: &mut SsaOperand, replacements: &BTreeMap<u32, SsaOperand>) {
    match operand {
        SsaOperand::Value(value) => {
            if let Some(replacement) = replacement_operand(*value, replacements) {
                *operand = replacement;
            }
        }
        SsaOperand::CopyPlace(place) | SsaOperand::MovePlace(place) => {
            rewrite_place(place, replacements);
        }
        SsaOperand::Const(_) => {}
    }
}

fn rewrite_place(place: &mut SsaPlace, replacements: &BTreeMap<u32, SsaOperand>) {
    match place {
        SsaPlace::Deref(address) => rewrite_operand(address, replacements),
        SsaPlace::Index { base, index, .. } => {
            rewrite_place(base, replacements);
            rewrite_operand(index, replacements);
        }
        SsaPlace::Local(_) | SsaPlace::Global(_) => {}
    }
}

fn replacement_value(value: SsaValueId, replacements: &BTreeMap<u32, SsaOperand>) -> SsaValueId {
    match replacement_operand(value, replacements) {
        Some(SsaOperand::Value(value)) => value,
        Some(SsaOperand::Const(_))
        | Some(SsaOperand::CopyPlace(_))
        | Some(SsaOperand::MovePlace(_))
        | None => value,
    }
}

fn replacement_operand(
    value: SsaValueId,
    replacements: &BTreeMap<u32, SsaOperand>,
) -> Option<SsaOperand> {
    let mut current = value;
    let mut seen = Vec::new();
    loop {
        if seen.contains(&current.raw()) {
            return Some(SsaOperand::Value(current));
        }
        seen.push(current.raw());
        match replacements.get(&current.raw()).cloned() {
            Some(SsaOperand::Value(next)) => current = next,
            Some(other) => return Some(other),
            None => {
                return if current == value {
                    None
                } else {
                    Some(SsaOperand::Value(current))
                };
            }
        }
    }
}

fn fold_rvalue(rvalue: &SsaRvalue) -> Option<ConstValue> {
    match rvalue {
        SsaRvalue::Use(operand) => operand_const(operand),
        SsaRvalue::Unary { op, arg, ty } => fold_unary(*op, operand_const(arg)?, *ty),
        SsaRvalue::Binary { op, lhs, rhs, ty } => {
            fold_binary(*op, operand_const(lhs)?, operand_const(rhs)?, *ty)
        }
        SsaRvalue::Cast { arg, to, .. } => Some(operand_const(arg)?.cast_to(*to)),
        SsaRvalue::AddressOf(_) | SsaRvalue::Load(_) => None,
    }
}

fn fold_unary(op: MirUnaryOp, value: ConstValue, ty: ScalarType) -> Option<ConstValue> {
    match (op, ty) {
        (MirUnaryOp::Pos, _) => Some(value),
        (MirUnaryOp::Neg, ScalarType::I32) => Some(ConstValue::I32(value.to_i32().wrapping_neg())),
        (MirUnaryOp::Neg, ScalarType::F32) => Some(ConstValue::F32((-value.to_f32()).to_bits())),
        (MirUnaryOp::Not, _) => Some(ConstValue::I32(i32::from(!value.is_true()))),
    }
}

fn fold_binary(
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
        MirBinaryOp::Shl => fold_shift(lhs.to_i32(), rhs.to_i32(), i32::wrapping_shl),
        MirBinaryOp::Shr => fold_shift(lhs.to_i32(), rhs.to_i32(), |value, shift| value >> shift),
    }
}

fn fold_shift(value: i32, shift: i32, op: impl FnOnce(i32, u32) -> i32) -> Option<ConstValue> {
    if !(0..32).contains(&shift) {
        return None;
    }
    Some(ConstValue::I32(op(value, shift as u32)))
}

fn pure_rvalue_key(rvalue: &SsaRvalue) -> Option<String> {
    match rvalue {
        SsaRvalue::Unary { op, arg, ty } => {
            Some(format!("unary:{op:?}:{ty:?}:{}", operand_key(arg)))
        }
        SsaRvalue::Binary { op, lhs, rhs, ty } => {
            let mut lhs = operand_key(lhs);
            let mut rhs = operand_key(rhs);
            if is_commutative(*op) && rhs < lhs {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            Some(format!("binary:{op:?}:{ty:?}:{lhs}:{rhs}"))
        }
        SsaRvalue::Cast { arg, from, to } => {
            Some(format!("cast:{from:?}:{to:?}:{}", operand_key(arg)))
        }
        SsaRvalue::Use(_) | SsaRvalue::AddressOf(_) | SsaRvalue::Load(_) => None,
    }
}

fn is_commutative(op: MirBinaryOp) -> bool {
    matches!(
        op,
        MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Add
            | MirBinaryOp::Mul
            | MirBinaryOp::BitAnd
            | MirBinaryOp::BitOr
            | MirBinaryOp::BitXor
    )
}

fn operand_key(operand: &SsaOperand) -> String {
    format!("{operand:?}")
}

fn operand_const(operand: &SsaOperand) -> Option<ConstValue> {
    match operand {
        SsaOperand::Const(value) => Some(*value),
        SsaOperand::Value(_) | SsaOperand::CopyPlace(_) | SsaOperand::MovePlace(_) => None,
    }
}
