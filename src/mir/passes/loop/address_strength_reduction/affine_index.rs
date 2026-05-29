use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement,
};

#[derive(Debug, Clone)]
pub(super) struct AffineIndex {
    pub base: LocalId,
    pub scale: usize,
    pub offset: i32,
    pub prefix: Option<Operand>,
}

pub(super) fn affine_defs_for_induction(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    def_counts: &HashMap<LocalId, usize>,
    induction: LocalId,
) -> Result<HashMap<LocalId, AffineIndex>, CompileError> {
    let mut defs = HashMap::new();
    let mut block_ids = loop_blocks.iter().copied().collect::<Vec<_>>();
    block_ids.sort_by_key(|block| block.raw());
    let mut changed = true;
    while changed {
        changed = false;
        for block_id in &block_ids {
            let block = function
                .blocks
                .get(*block_id)
                .ok_or_else(|| CompileError::new("internal error: invalid loop block"))?;
            for statement in &block.statements {
                let Statement::Assign {
                    place: Place::Local(local),
                    rvalue,
                } = statement
                else {
                    continue;
                };
                if defs.contains_key(local) {
                    continue;
                }
                let Some(local_decl) = function.locals.get(*local) else {
                    continue;
                };
                if local_decl.kind != LocalKind::Temp
                    || def_counts.get(local).copied().unwrap_or(0) != 1
                {
                    continue;
                }
                if let Some(affine) = affine_rvalue(rvalue, induction, &defs, def_counts) {
                    defs.insert(*local, affine);
                    changed = true;
                }
            }
        }
    }
    Ok(defs)
}

fn affine_rvalue(
    rvalue: &Rvalue,
    induction: LocalId,
    defs: &HashMap<LocalId, AffineIndex>,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<AffineIndex> {
    match rvalue {
        Rvalue::Use(operand) => affine_operand(operand, induction, defs),
        Rvalue::Binary {
            op,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => match op {
            MirBinaryOp::Add => {
                let lhs_affine = affine_operand(lhs, induction, defs);
                let rhs_affine = affine_operand(rhs, induction, defs);
                if lhs_affine.is_some() && rhs_affine.is_some() {
                    None
                } else if let Some(lhs) = lhs_affine {
                    if let Some(offset) = const_i32(rhs) {
                        Some(lhs.with_offset(offset))
                    } else {
                        lhs.with_prefix(rhs, induction, def_counts)
                    }
                } else if let Some(rhs) = rhs_affine {
                    if let Some(offset) = const_i32(lhs) {
                        Some(rhs.with_offset(offset))
                    } else {
                        rhs.with_prefix(lhs, induction, def_counts)
                    }
                } else {
                    None
                }
            }
            MirBinaryOp::Sub => affine_operand(lhs, induction, defs).and_then(|lhs| {
                const_i32(rhs).map(|offset| lhs.with_offset(offset.wrapping_neg()))
            }),
            MirBinaryOp::Mul => {
                let lhs_affine = affine_operand(lhs, induction, defs);
                let rhs_affine = affine_operand(rhs, induction, defs);
                if lhs_affine.is_some() && rhs_affine.is_some() {
                    None
                } else if let Some(lhs) = lhs_affine {
                    positive_i32_const(rhs).and_then(|scale| lhs.with_scale(scale))
                } else if let Some(rhs) = rhs_affine {
                    positive_i32_const(lhs).and_then(|scale| rhs.with_scale(scale))
                } else {
                    None
                }
            }
            _ => None,
        },
        Rvalue::Binary { .. }
        | Rvalue::Unary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

impl AffineIndex {
    fn with_offset(self, offset: i32) -> Self {
        Self {
            base: self.base,
            scale: self.scale,
            offset: self.offset.wrapping_add(offset),
            prefix: self.prefix,
        }
    }

    fn with_scale(self, scale: usize) -> Option<Self> {
        if scale == 0 || self.prefix.is_some() {
            return None;
        }
        let scale_i32 = i32::try_from(scale).ok()?;
        Some(Self {
            base: self.base,
            scale: self.scale.checked_mul(scale)?,
            offset: self.offset.checked_mul(scale_i32)?,
            prefix: None,
        })
    }

    fn with_prefix(
        self,
        operand: &Operand,
        induction: LocalId,
        def_counts: &HashMap<LocalId, usize>,
    ) -> Option<Self> {
        if self.prefix.is_some() || !operand_is_affine_prefix(operand, induction, def_counts) {
            return None;
        }
        Some(Self {
            base: self.base,
            scale: self.scale,
            offset: self.offset,
            prefix: Some(operand.clone()),
        })
    }
}

pub(super) fn prefixed_base_place(
    base: &Place,
    prefix: Option<Operand>,
    stride: usize,
    element: ScalarType,
) -> Place {
    match prefix {
        Some(index) => Place::Index {
            base: Box::new(base.clone()),
            index,
            stride,
            element,
        },
        None => base.clone(),
    }
}

/// Returns true if `place` (used as an array base) is loop-invariant w.r.t. the inner loop.
pub(super) fn base_is_loop_invariant(
    function: &MirFunction,
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match place {
        Place::Global(_) => true,
        Place::Local(local) => {
            if *local == induction {
                return false;
            }
            if def_counts.contains_key(local) {
                return local_rvalue_is_loop_invariant(function, *local, induction, def_counts);
            }
            true
        }
        Place::Index { base, index, .. } => {
            base_is_loop_invariant(function, base, induction, def_counts)
                && operand_is_loop_invariant_for_base(index, induction, def_counts)
        }
        Place::Deref(local) => {
            if *local == induction {
                return false;
            }
            !def_counts.contains_key(local)
        }
    }
}

fn local_rvalue_is_loop_invariant(
    function: &MirFunction,
    local: LocalId,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    if def_counts.get(&local).copied().unwrap_or(0) != 1 {
        return false;
    }
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(dst),
                rvalue,
            } = statement
            {
                if *dst == local {
                    return rvalue_is_loop_invariant_for_base(rvalue, induction, def_counts);
                }
            }
        }
    }
    false
}

fn rvalue_is_loop_invariant_for_base(
    rvalue: &Rvalue,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match rvalue {
        Rvalue::Use(op) => operand_is_loop_invariant_for_base(op, induction, def_counts),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_loop_invariant_for_base(lhs, induction, def_counts)
                && operand_is_loop_invariant_for_base(rhs, induction, def_counts)
        }
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_is_loop_invariant_for_base(arg, induction, def_counts)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_loop_invariant_for_base(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => *local != induction && !def_counts.contains_key(local),
            Place::Global(_) => true,
            _ => false,
        },
    }
}

fn operand_is_affine_prefix(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    let Operand::Copy(place) = operand else {
        return false;
    };
    match place.as_ref() {
        Place::Local(local) => *local != induction && !def_counts.contains_key(local),
        Place::Global(_) => true,
        Place::Deref(_) | Place::Index { .. } => {
            base_is_prefix_loop_invariant(place, induction, def_counts)
        }
    }
}

fn base_is_prefix_loop_invariant(
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match place {
        Place::Global(_) => true,
        Place::Local(local) => *local != induction && !def_counts.contains_key(local),
        Place::Deref(local) => *local != induction && !def_counts.contains_key(local),
        Place::Index { base, index, .. } => {
            base_is_prefix_loop_invariant(base, induction, def_counts)
                && operand_is_loop_invariant_for_base(index, induction, def_counts)
        }
    }
}

pub(super) fn affine_operand(
    operand: &Operand,
    induction: LocalId,
    defs: &HashMap<LocalId, AffineIndex>,
) -> Option<AffineIndex> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) if *local == induction => Some(AffineIndex {
                base: induction,
                scale: 1,
                offset: 0,
                prefix: None,
            }),
            Place::Local(local) => defs.get(local).cloned(),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(_) => None,
    }
}

fn const_i32(operand: &Operand) -> Option<i32> {
    let Operand::Const(value) = operand else {
        return None;
    };
    Some(value.to_i32())
}

fn positive_i32_const(operand: &Operand) -> Option<usize> {
    let value = const_i32(operand)?;
    if value > 0 {
        usize::try_from(value).ok()
    } else {
        None
    }
}
