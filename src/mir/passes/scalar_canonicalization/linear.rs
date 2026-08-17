use std::collections::{BTreeMap, BTreeSet};

use crate::hir::{ConstValue, ScalarType};
use crate::mir::core::expr::rvalue_i32_const;
use crate::mir::passes::scalar_canonicalization::{ScalarRule, ScalarRuleContext};
use crate::mir::{LocalId, MirBinaryOp, MirUnaryOp, Operand, Place, Rvalue};

const RULES: &[ScalarRule] = &[ScalarRule::new("linear_i32_const", linear_i32_const)];

pub(super) fn rules() -> &'static [ScalarRule] {
    RULES
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct LinearExpr {
    terms: BTreeMap<LocalId, i32>,
    constant: i32,
}

impl LinearExpr {
    fn constant(value: i32) -> Self {
        Self {
            terms: BTreeMap::new(),
            constant: value,
        }
    }

    fn local(local: LocalId) -> Self {
        let mut terms = BTreeMap::new();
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

fn linear_i32_const(context: &ScalarRuleContext, rvalue: &Rvalue) -> Option<Rvalue> {
    if !matches!(
        rvalue,
        Rvalue::Binary {
            op: MirBinaryOp::Add | MirBinaryOp::Sub,
            ty: ScalarType::I32,
            ..
        }
    ) {
        return None;
    }
    let mut visiting = BTreeSet::new();
    linear_rvalue(context, rvalue, &mut visiting)?
        .as_i32_const()
        .map(rvalue_i32_const)
}

fn linear_rvalue(
    context: &ScalarRuleContext,
    rvalue: &Rvalue,
    visiting: &mut BTreeSet<LocalId>,
) -> Option<LinearExpr> {
    match rvalue {
        Rvalue::Use(operand) => linear_operand(context, operand, visiting),
        Rvalue::Unary {
            op: MirUnaryOp::Neg,
            arg,
            ty: ScalarType::I32,
        } => Some(linear_operand(context, arg, visiting)?.neg()),
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => Some(
            linear_operand(context, lhs, visiting)?.add(&linear_operand(context, rhs, visiting)?),
        ),
        Rvalue::Binary {
            op: MirBinaryOp::Sub,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => Some(
            linear_operand(context, lhs, visiting)?.sub(&linear_operand(context, rhs, visiting)?),
        ),
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_)
        | Rvalue::LoadPointer { .. } => None,
    }
}

fn linear_operand(
    context: &ScalarRuleContext,
    operand: &Operand,
    visiting: &mut BTreeSet<LocalId>,
) -> Option<LinearExpr> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(LinearExpr::constant(*value)),
        Operand::Copy(place) => {
            let Place::Local(local) = place.as_ref() else {
                return None;
            };
            if !visiting.insert(*local) {
                return Some(LinearExpr::local(*local));
            }
            let expr = context
                .local_def(operand)
                .and_then(|rvalue| linear_rvalue(context, rvalue, visiting))
                .unwrap_or_else(|| LinearExpr::local(*local));
            visiting.remove(local);
            Some(expr)
        }
        Operand::Const(ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. })
        | Operand::Move(_) => None,
    }
}
