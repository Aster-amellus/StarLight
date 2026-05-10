use std::collections::HashMap;

use crate::mir::{
    LocalId, MirBinaryOp, MirFunction, Operand,
    Place, Rvalue, Statement,
};
use crate::hir::types::ConstValue;

pub fn find_basic_induction_variables(
    function: &MirFunction,
) -> HashMap<LocalId, InductionVar> {
    let mut ivars = HashMap::new();

    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs,
                    rhs,
                    ..  // ty
                },
            } = statement
            {
                if let Operand::Copy(place) = lhs {
                    if let Place::Local(base) = place.as_ref() {
                        if *base == *local || rhs_is_const_one(rhs) {
                            ivars.insert(
                                *local,
                                InductionVar {
                                    local: *local,
                                    step: detect_step(rhs),
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    ivars
}

#[derive(Debug, Clone)]
pub struct InductionVar {
    pub local: LocalId,
    pub step: i32,
}

fn rhs_is_const_one(op: &Operand) -> bool {
    matches!(op, Operand::Const(ConstValue::I32(1)))
}

fn detect_step(op: &Operand) -> i32 {
    if let Operand::Const(ConstValue::I32(v)) = op {
        *v
    } else {
        1
    }
}
