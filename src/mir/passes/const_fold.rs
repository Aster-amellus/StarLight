use crate::error::CompileError;
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirUnaryOp, Operand,
    Place, Rvalue, Statement, Terminator,
};

pub struct ConstFold;

impl MirPass for ConstFold {
    fn name(&self) -> &'static str {
        "const-fold"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            fold_function(function);
        }
        Ok(())
    }
}

fn fold_function(function: &mut MirFunction) {
    let local_kinds = function
        .locals
        .iter()
        .map(|(_, local)| local.kind)
        .collect::<Vec<_>>();
    for (_, block) in function.blocks.iter_mut() {
        fold_block(block, &local_kinds);
    }
}

fn fold_block(block: &mut BasicBlock, local_kinds: &[LocalKind]) {
    let mut consts = vec![None; local_kinds.len()];
    for statement in &mut block.statements {
        fold_statement(statement, local_kinds, &mut consts);
    }
    fold_terminator(&mut block.terminator, local_kinds, &mut consts);
}

fn fold_statement(
    statement: &mut Statement,
    local_kinds: &[LocalKind],
    consts: &mut [Option<crate::hir::ConstValue>],
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place_operands(place, consts);
            rewrite_rvalue_operands(rvalue, consts);
            if let Some(value) = fold_rvalue(rvalue) {
                *rvalue = Rvalue::Use(Operand::Const(value));
            }
            update_assigned_place(place, rvalue, local_kinds, consts);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(address, consts);
            rewrite_operand(value, consts);
            consts.fill(None);
        }
        Statement::ZeroInit { place, .. } => {
            rewrite_place_operands(place, consts);
            consts.fill(None);
        }
    }
}

fn fold_terminator(
    terminator: &mut Terminator,
    _local_kinds: &[LocalKind],
    consts: &mut [Option<crate::hir::ConstValue>],
) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::SwitchBool { discr, .. } => rewrite_operand(discr, consts),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, consts);
            }
            if let Some(destination) = destination {
                rewrite_place_operands(destination, consts);
            }
            consts.fill(None);
        }
        Terminator::Return(value) => {
            if let Some(value) = value {
                rewrite_operand(value, consts);
            }
        }
    }
}

fn update_assigned_place(
    place: &Place,
    rvalue: &Rvalue,
    local_kinds: &[LocalKind],
    consts: &mut [Option<crate::hir::ConstValue>],
) {
    match place {
        Place::Local(local) if is_temp(local_kinds, *local) => {
            consts[local.raw() as usize] = rvalue_const(rvalue);
        }
        Place::Local(_) | Place::Global(_) => {}
        Place::Deref(_) | Place::Index { .. } => consts.fill(None),
    }
}

fn rewrite_rvalue_operands(rvalue: &mut Rvalue, consts: &[Option<crate::hir::ConstValue>]) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, consts),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => rewrite_operand(arg, consts),
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, consts);
            rewrite_operand(rhs, consts);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => rewrite_place_operands(place, consts),
    }
}

fn rewrite_operand(operand: &mut Operand, consts: &[Option<crate::hir::ConstValue>]) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => {
            if let Place::Local(local) = place.as_ref() {
                if let Some(value) = const_for_local(consts, *local) {
                    *operand = Operand::Const(value);
                    return;
                }
            }
            rewrite_place_operands(place, consts);
        }
    }
}

fn rewrite_place_operands(place: &mut Place, consts: &[Option<crate::hir::ConstValue>]) {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, index, .. } => {
            rewrite_place_operands(base, consts);
            rewrite_operand(index, consts);
        }
    }
}

fn fold_rvalue(rvalue: &Rvalue) -> Option<crate::hir::ConstValue> {
    match rvalue {
        Rvalue::Use(operand) => operand_const(operand),
        Rvalue::Unary { op, arg, ty } => fold_unary(*op, operand_const(arg)?, *ty),
        Rvalue::Binary { op, lhs, rhs, ty } => {
            fold_binary(*op, operand_const(lhs)?, operand_const(rhs)?, *ty)
        }
        Rvalue::Cast { arg, to, .. } => Some(operand_const(arg)?.cast_to(*to)),
        Rvalue::AddressOf(_) | Rvalue::Load(_) => None,
    }
}

fn rvalue_const(rvalue: &Rvalue) -> Option<crate::hir::ConstValue> {
    match rvalue {
        Rvalue::Use(operand) => operand_const(operand),
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn operand_const(operand: &Operand) -> Option<crate::hir::ConstValue> {
    match operand {
        Operand::Const(value) => Some(*value),
        Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn fold_unary(
    op: MirUnaryOp,
    value: crate::hir::ConstValue,
    ty: crate::hir::ScalarType,
) -> Option<crate::hir::ConstValue> {
    match (op, ty) {
        (MirUnaryOp::Pos, _) => Some(value),
        (MirUnaryOp::Neg, crate::hir::ScalarType::I32) => {
            Some(crate::hir::ConstValue::I32(value.to_i32().wrapping_neg()))
        }
        (MirUnaryOp::Neg, crate::hir::ScalarType::F32) => {
            Some(crate::hir::ConstValue::F32((-value.to_f32()).to_bits()))
        }
        (MirUnaryOp::Not, _) => Some(crate::hir::ConstValue::I32(i32::from(!value.is_true()))),
    }
}

fn fold_binary(
    op: MirBinaryOp,
    lhs: crate::hir::ConstValue,
    rhs: crate::hir::ConstValue,
    ty: crate::hir::ScalarType,
) -> Option<crate::hir::ConstValue> {
    let use_float = ty == crate::hir::ScalarType::F32;
    match op {
        MirBinaryOp::Or => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.is_true() || rhs.is_true(),
        ))),
        MirBinaryOp::And => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.is_true() && rhs.is_true(),
        ))),
        MirBinaryOp::Eq if use_float => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_f32() == rhs.to_f32(),
        ))),
        MirBinaryOp::Ne if use_float => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_f32() != rhs.to_f32(),
        ))),
        MirBinaryOp::Lt if use_float => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_f32() < rhs.to_f32(),
        ))),
        MirBinaryOp::Le if use_float => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_f32() <= rhs.to_f32(),
        ))),
        MirBinaryOp::Gt if use_float => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_f32() > rhs.to_f32(),
        ))),
        MirBinaryOp::Ge if use_float => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_f32() >= rhs.to_f32(),
        ))),
        MirBinaryOp::Add if use_float => Some(crate::hir::ConstValue::F32(
            (lhs.to_f32() + rhs.to_f32()).to_bits(),
        )),
        MirBinaryOp::Sub if use_float => Some(crate::hir::ConstValue::F32(
            (lhs.to_f32() - rhs.to_f32()).to_bits(),
        )),
        MirBinaryOp::Mul if use_float => Some(crate::hir::ConstValue::F32(
            (lhs.to_f32() * rhs.to_f32()).to_bits(),
        )),
        MirBinaryOp::Div if use_float => Some(crate::hir::ConstValue::F32(
            (lhs.to_f32() / rhs.to_f32()).to_bits(),
        )),
        MirBinaryOp::Eq => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_i32() == rhs.to_i32(),
        ))),
        MirBinaryOp::Ne => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_i32() != rhs.to_i32(),
        ))),
        MirBinaryOp::Lt => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_i32() < rhs.to_i32(),
        ))),
        MirBinaryOp::Le => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_i32() <= rhs.to_i32(),
        ))),
        MirBinaryOp::Gt => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_i32() > rhs.to_i32(),
        ))),
        MirBinaryOp::Ge => Some(crate::hir::ConstValue::I32(i32::from(
            lhs.to_i32() >= rhs.to_i32(),
        ))),
        MirBinaryOp::Add => Some(crate::hir::ConstValue::I32(
            lhs.to_i32().wrapping_add(rhs.to_i32()),
        )),
        MirBinaryOp::Sub => Some(crate::hir::ConstValue::I32(
            lhs.to_i32().wrapping_sub(rhs.to_i32()),
        )),
        MirBinaryOp::Mul => Some(crate::hir::ConstValue::I32(
            lhs.to_i32().wrapping_mul(rhs.to_i32()),
        )),
        MirBinaryOp::Div => lhs
            .to_i32()
            .checked_div(rhs.to_i32())
            .map(crate::hir::ConstValue::I32),
        MirBinaryOp::Rem => lhs
            .to_i32()
            .checked_rem(rhs.to_i32())
            .map(crate::hir::ConstValue::I32),
        MirBinaryOp::BitAnd => Some(crate::hir::ConstValue::I32(lhs.to_i32() & rhs.to_i32())),
        MirBinaryOp::BitOr => Some(crate::hir::ConstValue::I32(lhs.to_i32() | rhs.to_i32())),
        MirBinaryOp::BitXor => Some(crate::hir::ConstValue::I32(lhs.to_i32() ^ rhs.to_i32())),
        MirBinaryOp::Shl => fold_i32_shift(lhs.to_i32(), rhs.to_i32(), i32::wrapping_shl),
        MirBinaryOp::Shr => {
            fold_i32_shift(lhs.to_i32(), rhs.to_i32(), |value, shift| value >> shift)
        }
    }
}

fn fold_i32_shift(
    value: i32,
    shift: i32,
    op: impl FnOnce(i32, u32) -> i32,
) -> Option<crate::hir::ConstValue> {
    if !(0..32).contains(&shift) {
        return None;
    }
    Some(crate::hir::ConstValue::I32(op(value, shift as u32)))
}

fn const_for_local(
    consts: &[Option<crate::hir::ConstValue>],
    local: LocalId,
) -> Option<crate::hir::ConstValue> {
    consts.get(local.raw() as usize).copied().flatten()
}

fn is_temp(local_kinds: &[LocalKind], local: LocalId) -> bool {
    local_kinds
        .get(local.raw() as usize)
        .is_some_and(|kind| *kind == LocalKind::Temp)
}
