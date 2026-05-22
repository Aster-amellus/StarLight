use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, LocalId, MirBinaryOp, MirFunction, MirProgram, MirUnaryOp, Operand, Place, Rvalue,
    Statement, Terminator,
};

pub struct InstSimplify;

impl MirPass for InstSimplify {
    fn name(&self) -> &'static str {
        "inst-simplify"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            simplify_function(function);
        }
        Ok(())
    }
}

fn simplify_function(function: &mut MirFunction) {
    let local_kinds = function
        .locals
        .iter()
        .map(|(_, local)| local.kind)
        .collect::<Vec<_>>();
    for (_, block) in function.blocks.iter_mut() {
        simplify_block(block, &local_kinds);
    }
}

fn simplify_block(block: &mut BasicBlock, local_kinds: &[crate::mir::LocalKind]) {
    let mut bool_locals = HashSet::new();
    let mut defs = HashMap::<LocalId, Rvalue>::new();
    let mut linear_defs = HashMap::<LocalId, LinearExpr>::new();
    for statement in &mut block.statements {
        if let Statement::Assign { place, rvalue } = statement {
            if let Place::Local(local) = place {
                defs.remove(local);
                invalidate_linear_defs(*local, &mut linear_defs);
            } else {
                defs.clear();
                linear_defs.clear();
            }
            simplify_rvalue(rvalue, &bool_locals, &defs, &linear_defs);
            update_bool_local(place, rvalue, &mut bool_locals);
            update_local_def(place, rvalue, local_kinds, &mut defs);
            update_linear_def(place, rvalue, local_kinds, &mut linear_defs);
        } else {
            defs.clear();
            linear_defs.clear();
        }
    }
    if let Terminator::Return(Some(operand)) = &mut block.terminator {
        simplify_operand(operand);
    }
}

fn simplify_rvalue(
    rvalue: &mut Rvalue,
    bool_locals: &HashSet<LocalId>,
    defs: &HashMap<LocalId, Rvalue>,
    linear_defs: &HashMap<LocalId, LinearExpr>,
) {
    match rvalue {
        Rvalue::Use(operand) => simplify_operand(operand),
        Rvalue::Unary { op, arg, ty } => {
            simplify_operand(arg);
            if *op == MirUnaryOp::Pos {
                *rvalue = Rvalue::Use(arg.clone());
            } else if *op == MirUnaryOp::Not {
                if let Some(value) = operand_const(arg) {
                    *rvalue =
                        Rvalue::Use(Operand::Const(ConstValue::I32(i32::from(!value.is_true()))));
                }
            } else if *ty == ScalarType::I32 {
                if let Some(value) = operand_const(arg) {
                    *rvalue = Rvalue::Use(Operand::Const(ConstValue::I32(
                        value.to_i32().wrapping_neg(),
                    )));
                }
            }
        }
        Rvalue::Binary { op, lhs, rhs, ty } => {
            simplify_operand(lhs);
            simplify_operand(rhs);
            if *ty == ScalarType::I32 {
                if let Some(replacement) = simplify_i32_binary(*op, lhs, rhs, bool_locals) {
                    *rvalue = replacement;
                } else if let Some(replacement) = simplify_gate_binary(*op, lhs, rhs, defs) {
                    *rvalue = replacement;
                } else if let Some(replacement) =
                    simplify_linear_i32_binary(*op, lhs, rhs, linear_defs)
                {
                    *rvalue = replacement;
                }
            }
        }
        Rvalue::Cast { arg, from, to } => {
            simplify_operand(arg);
            if from == to {
                *rvalue = Rvalue::Use(arg.clone());
            }
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => {}
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct LinearExpr {
    terms: HashMap<LocalId, i32>,
    constant: i32,
}

impl LinearExpr {
    fn constant(value: i32) -> Self {
        Self {
            terms: HashMap::new(),
            constant: value,
        }
    }

    fn local(local: LocalId) -> Self {
        let mut terms = HashMap::new();
        terms.insert(local, 1);
        Self { terms, constant: 0 }
    }

    fn add(mut self, rhs: &Self) -> Self {
        self.constant = self.constant.wrapping_add(rhs.constant);
        for (local, coeff) in &rhs.terms {
            self.add_term(*local, *coeff);
        }
        self
    }

    fn sub(mut self, rhs: &Self) -> Self {
        self.constant = self.constant.wrapping_sub(rhs.constant);
        for (local, coeff) in &rhs.terms {
            self.add_term(*local, coeff.wrapping_neg());
        }
        self
    }

    fn neg(mut self) -> Self {
        self.constant = self.constant.wrapping_neg();
        for coeff in self.terms.values_mut() {
            *coeff = coeff.wrapping_neg();
        }
        self.terms.retain(|_, coeff| *coeff != 0);
        self
    }

    fn add_term(&mut self, local: LocalId, coeff: i32) {
        let next = self
            .terms
            .get(&local)
            .copied()
            .unwrap_or(0)
            .wrapping_add(coeff);
        if next == 0 {
            self.terms.remove(&local);
        } else {
            self.terms.insert(local, next);
        }
    }

    fn as_i32_const(&self) -> Option<i32> {
        self.terms.is_empty().then_some(self.constant)
    }
}

fn simplify_linear_i32_binary(
    op: MirBinaryOp,
    lhs: &Operand,
    rhs: &Operand,
    linear_defs: &HashMap<LocalId, LinearExpr>,
) -> Option<Rvalue> {
    let expr = match op {
        MirBinaryOp::Add => {
            linear_operand(lhs, linear_defs)?.add(&linear_operand(rhs, linear_defs)?)
        }
        MirBinaryOp::Sub => {
            linear_operand(lhs, linear_defs)?.sub(&linear_operand(rhs, linear_defs)?)
        }
        _ => return None,
    };
    expr.as_i32_const()
        .map(|value| Rvalue::Use(Operand::Const(ConstValue::I32(value))))
}

fn update_linear_def(
    place: &Place,
    rvalue: &Rvalue,
    local_kinds: &[crate::mir::LocalKind],
    linear_defs: &mut HashMap<LocalId, LinearExpr>,
) {
    let Place::Local(local) = place else {
        return;
    };
    if is_temp(local_kinds, *local) {
        if let Some(expr) = linear_rvalue(rvalue, linear_defs) {
            linear_defs.insert(*local, expr);
        } else {
            linear_defs.remove(local);
        }
    } else {
        linear_defs.remove(local);
    }
}

fn invalidate_linear_defs(local: LocalId, linear_defs: &mut HashMap<LocalId, LinearExpr>) {
    linear_defs.remove(&local);
    linear_defs.retain(|_, expr| !expr.terms.contains_key(&local));
}

fn linear_rvalue(
    rvalue: &Rvalue,
    linear_defs: &HashMap<LocalId, LinearExpr>,
) -> Option<LinearExpr> {
    match rvalue {
        Rvalue::Use(operand) => linear_operand(operand, linear_defs),
        Rvalue::Unary {
            op: MirUnaryOp::Neg,
            arg,
            ty: ScalarType::I32,
        } => Some(linear_operand(arg, linear_defs)?.neg()),
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => Some(linear_operand(lhs, linear_defs)?.add(&linear_operand(rhs, linear_defs)?)),
        Rvalue::Binary {
            op: MirBinaryOp::Sub,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => Some(linear_operand(lhs, linear_defs)?.sub(&linear_operand(rhs, linear_defs)?)),
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn linear_operand(
    operand: &Operand,
    linear_defs: &HashMap<LocalId, LinearExpr>,
) -> Option<LinearExpr> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(LinearExpr::constant(*value)),
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => linear_defs
                .get(local)
                .cloned()
                .or_else(|| Some(LinearExpr::local(*local))),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => None,
    }
}

fn update_local_def(
    place: &Place,
    rvalue: &Rvalue,
    local_kinds: &[crate::mir::LocalKind],
    defs: &mut HashMap<LocalId, Rvalue>,
) {
    let Place::Local(local) = place else {
        return;
    };
    if is_temp(local_kinds, *local) && rvalue_is_pure_local(rvalue) {
        defs.insert(*local, rvalue.clone());
    } else {
        defs.remove(local);
    }
}

fn update_bool_local(place: &Place, rvalue: &Rvalue, bool_locals: &mut HashSet<LocalId>) {
    let Place::Local(local) = place else {
        return;
    };
    if rvalue_is_bool(rvalue, bool_locals) {
        bool_locals.insert(*local);
    } else {
        bool_locals.remove(local);
    }
}

fn simplify_operand(_operand: &mut Operand) {}

fn simplify_i32_binary(
    op: MirBinaryOp,
    lhs: &Operand,
    rhs: &Operand,
    bool_locals: &HashSet<LocalId>,
) -> Option<Rvalue> {
    match op {
        MirBinaryOp::Add => {
            if is_i32_const(rhs, 0) {
                Some(Rvalue::Use(lhs.clone()))
            } else if is_i32_const(lhs, 0) {
                Some(Rvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Sub => {
            if is_i32_const(rhs, 0) {
                Some(Rvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Mul => {
            if is_i32_const(rhs, 0) || is_i32_const(lhs, 0) {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(0))))
            } else if is_i32_const(rhs, 1) {
                Some(Rvalue::Use(lhs.clone()))
            } else if is_i32_const(lhs, 1) {
                Some(Rvalue::Use(rhs.clone()))
            } else if let Some(shift) = positive_power_of_two_shift(rhs) {
                Some(Rvalue::Binary {
                    op: MirBinaryOp::Shl,
                    lhs: lhs.clone(),
                    rhs: Operand::Const(ConstValue::I32(shift)),
                    ty: ScalarType::I32,
                })
            } else {
                positive_power_of_two_shift(lhs).map(|shift| Rvalue::Binary {
                    op: MirBinaryOp::Shl,
                    lhs: rhs.clone(),
                    rhs: Operand::Const(ConstValue::I32(shift)),
                    ty: ScalarType::I32,
                })
            }
        }
        MirBinaryOp::Div => {
            if is_i32_const(rhs, 1) {
                Some(Rvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Rem => {
            if is_i32_const(rhs, 1) {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(0))))
            } else {
                None
            }
        }
        MirBinaryOp::And => {
            if is_i32_const(rhs, 0) || is_i32_const(lhs, 0) {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(0))))
            } else if is_i32_const(rhs, 1) {
                Some(bool_norm_rvalue(lhs, bool_locals))
            } else if is_i32_const(lhs, 1) {
                Some(bool_norm_rvalue(rhs, bool_locals))
            } else {
                None
            }
        }
        MirBinaryOp::Or => {
            if is_i32_const(rhs, 1) || is_i32_const(lhs, 1) {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(1))))
            } else if is_i32_const(rhs, 0) {
                Some(bool_norm_rvalue(lhs, bool_locals))
            } else if is_i32_const(lhs, 0) {
                Some(bool_norm_rvalue(rhs, bool_locals))
            } else {
                None
            }
        }
        MirBinaryOp::BitAnd => {
            if is_i32_const(rhs, 0) || is_i32_const(lhs, 0) {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(0))))
            } else if is_i32_const(rhs, -1) {
                Some(Rvalue::Use(lhs.clone()))
            } else if is_i32_const(lhs, -1) {
                Some(Rvalue::Use(rhs.clone()))
            } else if is_i32_const(rhs, 1) && operand_is_bool(lhs, bool_locals) {
                Some(Rvalue::Use(lhs.clone()))
            } else if is_i32_const(lhs, 1) && operand_is_bool(rhs, bool_locals) {
                Some(Rvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::BitOr => {
            if is_i32_const(rhs, 0) {
                Some(Rvalue::Use(lhs.clone()))
            } else if is_i32_const(lhs, 0) {
                Some(Rvalue::Use(rhs.clone()))
            } else if (is_i32_const(rhs, 1) && operand_is_bool(lhs, bool_locals))
                || (is_i32_const(lhs, 1) && operand_is_bool(rhs, bool_locals))
            {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(1))))
            } else if lhs == rhs {
                Some(Rvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::BitXor => {
            if is_i32_const(rhs, 0) {
                Some(Rvalue::Use(lhs.clone()))
            } else if is_i32_const(lhs, 0) {
                Some(Rvalue::Use(rhs.clone()))
            } else if lhs == rhs {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(0))))
            } else {
                None
            }
        }
        MirBinaryOp::Shl | MirBinaryOp::Shr => {
            if is_i32_const(rhs, 0) {
                Some(Rvalue::Use(lhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Eq => {
            if lhs == rhs {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(1))))
            } else {
                None
            }
        }
        MirBinaryOp::Ne => {
            if lhs == rhs {
                Some(Rvalue::Use(Operand::Const(ConstValue::I32(0))))
            } else if is_i32_const(rhs, 0) && operand_is_bool(lhs, bool_locals) {
                Some(Rvalue::Use(lhs.clone()))
            } else if is_i32_const(lhs, 0) && operand_is_bool(rhs, bool_locals) {
                Some(Rvalue::Use(rhs.clone()))
            } else {
                None
            }
        }
        MirBinaryOp::Lt | MirBinaryOp::Le | MirBinaryOp::Gt | MirBinaryOp::Ge => None,
    }
}

fn bool_norm_rvalue(operand: &Operand, bool_locals: &HashSet<LocalId>) -> Rvalue {
    if let Some(value) = operand_const(operand) {
        return Rvalue::Use(Operand::Const(ConstValue::I32(i32::from(value.is_true()))));
    }
    if operand_is_bool(operand, bool_locals) {
        return Rvalue::Use(operand.clone());
    }
    Rvalue::Binary {
        op: MirBinaryOp::Ne,
        lhs: operand.clone(),
        rhs: Operand::Const(ConstValue::I32(0)),
        ty: ScalarType::I32,
    }
}

fn simplify_gate_binary(
    op: MirBinaryOp,
    lhs: &Operand,
    rhs: &Operand,
    defs: &HashMap<LocalId, Rvalue>,
) -> Option<Rvalue> {
    if op != MirBinaryOp::BitAnd {
        return None;
    }
    xor_from_or_and_not(lhs, rhs, defs).or_else(|| xor_from_or_and_not(rhs, lhs, defs))
}

fn xor_from_or_and_not(
    maybe_or: &Operand,
    maybe_not_and: &Operand,
    defs: &HashMap<LocalId, Rvalue>,
) -> Option<Rvalue> {
    let (or_lhs, or_rhs) = binary_def(maybe_or, defs, MirBinaryOp::BitOr)?;
    let (and_lhs, and_rhs) = not_of_binary_def(maybe_not_and, defs, MirBinaryOp::BitAnd)?;
    if !same_operand_pair(or_lhs, or_rhs, and_lhs, and_rhs) {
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
    operand: &Operand,
    defs: &'a HashMap<LocalId, Rvalue>,
    expected: MirBinaryOp,
) -> Option<(&'a Operand, &'a Operand)> {
    let Rvalue::Binary { op, lhs, rhs, ty } = local_def(operand, defs)? else {
        return None;
    };
    if *op == expected && *ty == ScalarType::I32 {
        Some((lhs, rhs))
    } else {
        None
    }
}

fn not_of_binary_def<'a>(
    operand: &Operand,
    defs: &'a HashMap<LocalId, Rvalue>,
    expected: MirBinaryOp,
) -> Option<(&'a Operand, &'a Operand)> {
    let Rvalue::Unary {
        op: MirUnaryOp::Not,
        arg,
        ..
    } = local_def(operand, defs)?
    else {
        return None;
    };
    binary_def(arg, defs, expected)
}

fn local_def<'a>(operand: &Operand, defs: &'a HashMap<LocalId, Rvalue>) -> Option<&'a Rvalue> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    defs.get(local)
}

fn same_operand_pair(a: &Operand, b: &Operand, c: &Operand, d: &Operand) -> bool {
    (a == c && b == d) || (a == d && b == c)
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
                MirBinaryOp::Or
                    | MirBinaryOp::And
                    | MirBinaryOp::Eq
                    | MirBinaryOp::Ne
                    | MirBinaryOp::Lt
                    | MirBinaryOp::Le
                    | MirBinaryOp::Gt
                    | MirBinaryOp::Ge
            ) || (matches!(
                op,
                MirBinaryOp::BitAnd | MirBinaryOp::BitOr | MirBinaryOp::BitXor
            ) && operand_is_bool(lhs, bool_locals)
                && operand_is_bool(rhs, bool_locals))
        }
        Rvalue::Unary { .. } | Rvalue::Cast { .. } | Rvalue::AddressOf(_) | Rvalue::Load(_) => {
            false
        }
    }
}

fn operand_is_bool(operand: &Operand, bool_locals: &HashSet<LocalId>) -> bool {
    match operand {
        Operand::Const(value) => matches!(value, ConstValue::I32(0 | 1)),
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => bool_locals.contains(local),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
        },
    }
}

fn is_i32_const(operand: &Operand, expected: i32) -> bool {
    operand_const(operand).is_some_and(|value| value.to_i32() == expected)
}

fn positive_power_of_two_shift(operand: &Operand) -> Option<i32> {
    let value = operand_const(operand)?.to_i32();
    (value > 1 && (value & (value - 1)) == 0).then_some(value.trailing_zeros() as i32)
}

fn operand_const(operand: &Operand) -> Option<ConstValue> {
    match operand {
        Operand::Const(value) => Some(*value),
        Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn rvalue_is_pure_local(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_local_or_const(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_local_or_const(arg),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_local_or_const(lhs) && operand_is_local_or_const(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_local_or_const(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => matches!(place.as_ref(), Place::Local(_)),
        Operand::Move(_) => false,
    }
}

fn is_temp(local_kinds: &[crate::mir::LocalKind], local: LocalId) -> bool {
    local_kinds
        .get(local.raw() as usize)
        .is_some_and(|kind| *kind == crate::mir::LocalKind::Temp)
}
