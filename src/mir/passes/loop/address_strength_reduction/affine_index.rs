use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::DominatorTree;
use crate::mir::analysis::affine::{AffineExpr, AffineResolver};
use crate::mir::{BasicBlockId, LocalId, LocalKind, MirFunction, Operand, Place, Statement};

#[derive(Debug, Clone)]
pub(super) struct AffineIndex {
    pub scale: usize,
    pub offset: i32,
    pub prefix: Option<Operand>,
    pub definition: Option<AffineDefinition>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct AffineDefinition {
    pub local: LocalId,
    pub block: BasicBlockId,
    pub statement: usize,
}

pub(super) fn affine_defs_for_induction(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    def_counts: &HashMap<LocalId, usize>,
    induction: LocalId,
    dom: &DominatorTree,
) -> Result<HashMap<LocalId, AffineIndex>, CompileError> {
    // This syntactic resolver only catalogs candidate scalar index temporaries.
    // Rewrite authorization is performed later at each real use and seed point
    // with shared reaching-definition and range/no-wrap proofs.
    let variables = function
        .locals
        .iter()
        .filter_map(|(local, _)| {
            (local == induction || !def_counts.contains_key(&local)).then_some(local)
        })
        .collect::<Vec<_>>();
    let mut defs = HashMap::new();
    let mut block_ids = loop_blocks.iter().copied().collect::<Vec<_>>();
    block_ids.sort_by_key(|block| block.raw());
    for block_id in block_ids {
        let block = function
            .blocks
            .get(block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid loop block"))?;
        let resolver = AffineResolver::at_block_end(function, dom, block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid affine use block"))?;
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            else {
                continue;
            };
            if function
                .locals
                .get(*local)
                .is_none_or(|decl| decl.kind != LocalKind::Temp)
                || def_counts.get(local).copied() != Some(1)
            {
                continue;
            }
            let Some(expression) = resolver.resolve(*local, &variables) else {
                continue;
            };
            if let Some(mut index) = decompose_affine_index(&expression, induction, def_counts) {
                index.definition = Some(AffineDefinition {
                    local: *local,
                    block: block_id,
                    statement: statement_index,
                });
                defs.insert(*local, index);
            }
        }
    }
    Ok(defs)
}

fn decompose_affine_index(
    expression: &AffineExpr,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<AffineIndex> {
    let scale = usize::try_from(expression.coeff(induction)).ok()?;
    if scale == 0 {
        return None;
    }
    let offset = i32::try_from(expression.constant_value()).ok()?;
    let mut prefix = None;
    for local in expression.locals() {
        if local == induction {
            continue;
        }
        if prefix.is_some() || expression.coeff(local) != 1 || def_counts.contains_key(&local) {
            return None;
        }
        prefix = Some(crate::mir::core::expr::copy_local(local));
    }
    Some(AffineIndex {
        scale,
        offset,
        prefix,
        definition: None,
    })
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
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
) -> bool {
    match place {
        Place::Global(_) => true,
        Place::Local(local) => {
            *local != induction && !def_counts.contains_key(local) && !address_taken.contains(local)
        }
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            base_is_loop_invariant(base, induction, def_counts, address_taken)
                && operand_is_loop_invariant_for_base(index, induction, def_counts, address_taken)
        }
        Place::Deref(local) => {
            if *local == induction {
                return false;
            }
            !def_counts.contains_key(local) && !address_taken.contains(local)
        }
    }
}

fn operand_is_loop_invariant_for_base(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => {
                *local != induction
                    && !def_counts.contains_key(local)
                    && !address_taken.contains(local)
            }
            // A global place has a stable address, but copying it obtains a
            // memory value. Without a loop memory-version proof that value is
            // not an invariant address input.
            Place::Global(_)
            | Place::Deref(_)
            | Place::Index { .. }
            | Place::PointerIndex { .. } => false,
        },
        // Replacing an indexed place by a cursor removes evaluation of this
        // operand on every use. Stable value is insufficient for `Move`, whose
        // storage-consumption effect is part of MIR semantics.
        Operand::Move(_) => false,
    }
}

pub(super) fn affine_operand(
    operand: &Operand,
    induction: LocalId,
    defs: &HashMap<LocalId, AffineIndex>,
) -> Option<AffineIndex> {
    match operand {
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) if *local == induction => Some(AffineIndex {
                scale: 1,
                offset: 0,
                prefix: None,
                definition: None,
            }),
            Place::Local(local) => defs.get(local).cloned(),
            Place::Global(_)
            | Place::Deref(_)
            | Place::Index { .. }
            | Place::PointerIndex { .. } => None,
        },
        Operand::Const(_) | Operand::Move(_) => None,
    }
}
