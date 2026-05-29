use std::collections::{BTreeMap, HashMap};

use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::mir::analysis::NaturalLoop;
use crate::mir::core::expr::copy_local;
use crate::mir::{BasicBlockId, LocalId, MirFunction, Operand, Place, Rvalue, Statement};

use super::affine_index::{AffineIndex, affine_operand, prefixed_base_place};
use super::candidate::{Candidate, Induction};

pub(super) struct AddressStrengthReductionPlan {
    pub preheader: BasicBlockId,
    pub induction: Induction,
    pub affine_defs: HashMap<LocalId, AffineIndex>,
    pub candidates: Vec<Candidate>,
}

pub(super) fn apply(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    plan: AddressStrengthReductionPlan,
) -> Result<(), CompileError> {
    let by_key = plan
        .candidates
        .iter()
        .map(|candidate| (candidate.target.clone(), candidate.clone()))
        .collect::<BTreeMap<_, _>>();
    let preheader_block = function
        .blocks
        .get_mut(plan.preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid loop preheader"))?;
    for candidate in &plan.candidates {
        preheader_block.statements.push(Statement::Assign {
            place: Place::Local(candidate.ptr),
            rvalue: Rvalue::AddressOf(candidate.target.clone()),
        });
    }

    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for statement in &mut block.statements {
            rewrite_statement_places(statement, &by_key, plan.induction.local, &plan.affine_defs);
        }
    }

    let latch = function
        .blocks
        .get_mut(natural_loop.latch)
        .ok_or_else(|| CompileError::new("internal error: invalid loop latch"))?;
    for candidate in &plan.candidates {
        latch.statements.push(Statement::Assign {
            place: Place::Local(candidate.ptr),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Deref(candidate.ptr)),
                index: Operand::Const(ConstValue::I32(plan.induction.step)),
                stride: candidate.stride,
                element: candidate.element,
            }),
        });
    }
    Ok(())
}

fn rewrite_statement_places(
    statement: &mut Statement,
    candidates: &BTreeMap<Place, Candidate>,
    induction: LocalId,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place(place, candidates, induction, affine_defs);
            rewrite_rvalue(rvalue, candidates, induction, affine_defs);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(address, candidates, induction, affine_defs);
            rewrite_operand(value, candidates, induction, affine_defs);
        }
        Statement::ZeroInit { place, .. } => {
            rewrite_place(place, candidates, induction, affine_defs)
        }
    }
}

fn rewrite_rvalue(
    rvalue: &mut Rvalue,
    candidates: &BTreeMap<Place, Candidate>,
    induction: LocalId,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, candidates, induction, affine_defs),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand(arg, candidates, induction, affine_defs);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, candidates, induction, affine_defs);
            rewrite_operand(rhs, candidates, induction, affine_defs);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            rewrite_place(place, candidates, induction, affine_defs);
        }
    }
}

fn rewrite_operand(
    operand: &mut Operand,
    candidates: &BTreeMap<Place, Candidate>,
    induction: LocalId,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        rewrite_place(place, candidates, induction, affine_defs);
    }
}

fn rewrite_place(
    place: &mut Place,
    candidates: &BTreeMap<Place, Candidate>,
    induction: LocalId,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) {
    match place {
        Place::Index {
            base,
            index,
            stride,
            element,
        } => {
            rewrite_place(base, candidates, induction, affine_defs);
            rewrite_operand(index, candidates, induction, affine_defs);
            let Some(affine) = affine_operand(index, induction, affine_defs) else {
                return;
            };
            let Some(scaled_stride) = stride.checked_mul(affine.scale) else {
                return;
            };
            let normalized = Place::Index {
                base: Box::new(prefixed_base_place(
                    base,
                    affine.prefix.clone(),
                    *stride,
                    *element,
                )),
                index: copy_local(affine.base),
                stride: scaled_stride,
                element: *element,
            };
            if let Some(candidate) = candidates.get(&normalized) {
                if affine.offset == 0 {
                    *place = Place::Deref(candidate.ptr);
                } else {
                    *place = Place::Index {
                        base: Box::new(Place::Deref(candidate.ptr)),
                        index: Operand::Const(ConstValue::I32(affine.offset)),
                        stride: *stride,
                        element: *element,
                    };
                }
            }
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
    }
}
