use std::collections::{BTreeMap, HashMap};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::NaturalLoop;
use crate::mir::core::expr::copy_local;
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement,
};

use super::affine_index::{AffineIndex, affine_operand, prefixed_base_place};
use super::candidate::{Candidate, Induction};

pub(super) struct AddressStrengthReductionPlan {
    pub preheader: BasicBlockId,
    pub induction: Induction,
    pub affine_defs: HashMap<LocalId, AffineIndex>,
    pub def_counts: HashMap<LocalId, usize>,
    pub candidates: Vec<Candidate>,
}

#[derive(Clone, Copy)]
struct PrefixOffset {
    base: LocalId,
    offset: i32,
}

const MAX_IMM12_INDEX_OFFSET_ELEMENTS: usize = 511;

struct RewriteContext<'a> {
    candidates: &'a BTreeMap<Place, Candidate>,
    induction: LocalId,
    affine_defs: &'a HashMap<LocalId, AffineIndex>,
    def_counts: &'a HashMap<LocalId, usize>,
    prefix_offsets: &'a HashMap<LocalId, PrefixOffset>,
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
    let prefix_offsets = collect_prefix_offsets(
        function,
        natural_loop,
        plan.preheader,
        plan.induction.local,
        &plan.def_counts,
    );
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

    {
        let rewrite_ctx = RewriteContext {
            candidates: &by_key,
            induction: plan.induction.local,
            affine_defs: &plan.affine_defs,
            def_counts: &plan.def_counts,
            prefix_offsets: &prefix_offsets,
        };
        for block_id in &natural_loop.blocks {
            let Some(block) = function.blocks.get_mut(*block_id) else {
                continue;
            };
            for statement in &mut block.statements {
                rewrite_statement_places(statement, &rewrite_ctx);
            }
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

fn rewrite_statement_places(statement: &mut Statement, ctx: &RewriteContext<'_>) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place(place, ctx);
            rewrite_rvalue(rvalue, ctx);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(address, ctx);
            rewrite_operand(value, ctx);
        }
        Statement::ZeroInit { place, .. } => rewrite_place(place, ctx),
    }
}

fn rewrite_rvalue(rvalue: &mut Rvalue, ctx: &RewriteContext<'_>) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, ctx),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand(arg, ctx);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, ctx);
            rewrite_operand(rhs, ctx);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            rewrite_place(place, ctx);
        }
    }
}

fn rewrite_operand(operand: &mut Operand, ctx: &RewriteContext<'_>) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        rewrite_place(place, ctx);
    }
}

fn rewrite_place(place: &mut Place, ctx: &RewriteContext<'_>) {
    if let Some(normalized) = nested_prefixed_normalized_place(place, ctx) {
        if let Some(candidate) = ctx.candidates.get(&normalized) {
            *place = Place::Deref(candidate.ptr);
            return;
        }
    }

    match place {
        Place::Index {
            base,
            index,
            stride,
            element,
        } => {
            rewrite_place(base, ctx);
            rewrite_operand(index, ctx);
            let Some(affine) = affine_operand(index, ctx.induction, ctx.affine_defs) else {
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
            if let Some(candidate) = ctx.candidates.get(&normalized) {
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
            } else if let Some(rewritten) = rewrite_via_constant_prefix_offset(
                &normalized,
                ctx.candidates,
                affine.offset,
                *stride,
                *element,
                ctx.induction,
                ctx.def_counts,
                ctx.prefix_offsets,
            ) {
                *place = rewritten;
            }
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
    }
}

fn nested_prefixed_normalized_place(place: &Place, ctx: &RewriteContext<'_>) -> Option<Place> {
    let Place::Index {
        base,
        index: suffix,
        stride: suffix_stride,
        element,
    } = place
    else {
        return None;
    };
    let Place::Index {
        base: root_base,
        index,
        stride: row_stride,
        element: row_element,
    } = base.as_ref()
    else {
        return None;
    };
    if row_element != element {
        return None;
    }
    let affine = affine_operand(index, ctx.induction, ctx.affine_defs)?;
    if affine.offset != 0 {
        return None;
    }
    let scaled_stride = row_stride.checked_mul(affine.scale)?;
    // Must match candidate.rs normalization exactly: A[i][j] becomes
    // A[j][i * row_stride] only when j is loop-invariant.
    let row_base = prefixed_base_place(root_base, affine.prefix.clone(), *row_stride, *element);
    Some(Place::Index {
        base: Box::new(Place::Index {
            base: Box::new(row_base),
            index: suffix.clone(),
            stride: *suffix_stride,
            element: *element,
        }),
        index: copy_local(affine.base),
        stride: scaled_stride,
        element: *element,
    })
}

// Adjacent rows often materialize their `j +/- c` index in the preheader while
// the cursor itself walks `k`. Keep only single-definition i32 prefix offsets so
// a `row +/- 1, k` access can become a direct load/store offset from `row, k`.
fn collect_prefix_offsets(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    preheader: BasicBlockId,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> HashMap<LocalId, PrefixOffset> {
    let mut offsets = HashMap::new();
    let mut block_ids = vec![preheader];
    block_ids.extend(natural_loop.blocks.iter().copied());
    block_ids.sort_by_key(|block| block.raw());
    block_ids.dedup();
    let scoped_def_counts = scoped_local_def_counts(function, &block_ids);
    let mut changed = true;
    while changed {
        changed = false;
        for block_id in &block_ids {
            let Some(block) = function.blocks.get(*block_id) else {
                continue;
            };
            for statement in &block.statements {
                let Statement::Assign {
                    place: Place::Local(local),
                    rvalue,
                } = statement
                else {
                    continue;
                };
                if offsets.contains_key(local)
                    || scoped_def_counts.get(local).copied().unwrap_or(0) != 1
                    || function
                        .locals
                        .get(*local)
                        .is_none_or(|decl| decl.kind != LocalKind::Temp)
                {
                    continue;
                }
                let Some(offset) = prefix_offset_rvalue(rvalue, induction, def_counts, &offsets)
                else {
                    continue;
                };
                offsets.insert(*local, offset);
                changed = true;
            }
        }
    }
    offsets
}

fn scoped_local_def_counts(
    function: &MirFunction,
    block_ids: &[BasicBlockId],
) -> HashMap<LocalId, usize> {
    let mut counts = HashMap::new();
    for block_id in block_ids {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            match statement {
                Statement::Assign {
                    place: Place::Local(local),
                    ..
                }
                | Statement::ZeroInit {
                    place: Place::Local(local),
                    ..
                } => {
                    *counts.entry(*local).or_insert(0) += 1;
                }
                Statement::Assign { .. } | Statement::ZeroInit { .. } | Statement::Store { .. } => {
                }
            }
        }
    }
    counts
}

fn prefix_offset_rvalue(
    rvalue: &Rvalue,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    offsets: &HashMap<LocalId, PrefixOffset>,
) -> Option<PrefixOffset> {
    match rvalue {
        Rvalue::Use(operand) => prefix_offset_operand(operand, induction, def_counts, offsets),
        Rvalue::Binary {
            op,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => match op {
            MirBinaryOp::Add => {
                if let Some(lhs_offset) = prefix_offset_operand(lhs, induction, def_counts, offsets)
                {
                    const_i32(rhs).and_then(|offset| lhs_offset.with_offset(offset))
                } else if let Some(rhs_offset) =
                    prefix_offset_operand(rhs, induction, def_counts, offsets)
                {
                    const_i32(lhs).and_then(|offset| rhs_offset.with_offset(offset))
                } else {
                    None
                }
            }
            MirBinaryOp::Sub => prefix_offset_operand(lhs, induction, def_counts, offsets)
                .and_then(|lhs_offset| {
                    const_i32(rhs)
                        .and_then(i32::checked_neg)
                        .and_then(|offset| lhs_offset.with_offset(offset))
                }),
            _ => None,
        },
        Rvalue::Binary { .. }
        | Rvalue::Unary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn prefix_offset_operand(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    offsets: &HashMap<LocalId, PrefixOffset>,
) -> Option<PrefixOffset> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    if *local == induction {
        return None;
    }
    if let Some(offset) = offsets.get(local) {
        return Some(*offset);
    }
    (!def_counts.contains_key(local)).then_some(PrefixOffset {
        base: *local,
        offset: 0,
    })
}

impl PrefixOffset {
    fn with_offset(self, offset: i32) -> Option<Self> {
        Some(Self {
            base: self.base,
            offset: self.offset.checked_add(offset)?,
        })
    }
}

fn const_i32(operand: &Operand) -> Option<i32> {
    let Operand::Const(ConstValue::I32(value)) = operand else {
        return None;
    };
    Some(*value)
}

fn rewrite_via_constant_prefix_offset(
    normalized: &Place,
    candidates: &BTreeMap<Place, Candidate>,
    inner_offset: i32,
    inner_stride: usize,
    inner_element: ScalarType,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    prefix_offsets: &HashMap<LocalId, PrefixOffset>,
) -> Option<Place> {
    let mut best = None::<(usize, i32, Place)>;
    for candidate in candidates.values() {
        let Some((delta, place)) = rewrite_with_candidate_prefix_offset(
            normalized,
            candidate,
            inner_offset,
            inner_stride,
            inner_element,
            induction,
            def_counts,
            prefix_offsets,
        ) else {
            continue;
        };
        let score = delta.unsigned_abs() as usize;
        if best
            .as_ref()
            .is_none_or(|(best_score, ..)| score < *best_score)
        {
            best = Some((score, delta, place));
        }
    }
    best.map(|(_, _, place)| place)
}

fn rewrite_with_candidate_prefix_offset(
    normalized: &Place,
    candidate: &Candidate,
    inner_offset: i32,
    inner_stride: usize,
    inner_element: ScalarType,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    prefix_offsets: &HashMap<LocalId, PrefixOffset>,
) -> Option<(i32, Place)> {
    let Place::Index {
        base: normalized_base,
        index: normalized_index,
        stride: normalized_stride,
        element: normalized_element,
    } = normalized
    else {
        return None;
    };
    let Place::Index {
        base: candidate_base,
        index: candidate_index,
        stride: candidate_stride,
        element: candidate_element,
    } = &candidate.target
    else {
        return None;
    };
    if normalized_index != candidate_index
        || normalized_stride != candidate_stride
        || normalized_element != candidate_element
    {
        return None;
    }
    let Some((delta, prefix_stride, prefix_element)) = prefix_delta(
        normalized_base,
        candidate_base,
        induction,
        def_counts,
        prefix_offsets,
    ) else {
        return None;
    };
    if delta == 0 {
        return None;
    }
    let abs_delta = delta.unsigned_abs() as usize;
    if prefix_stride.checked_mul(abs_delta)? > MAX_IMM12_INDEX_OFFSET_ELEMENTS {
        return None;
    }
    // Reusing a row-adjacent cursor is profitable only when the relative prefix
    // offset becomes a direct load/store immediate instead of another address tree.
    let mut rewritten = Place::Index {
        base: Box::new(Place::Deref(candidate.ptr)),
        index: Operand::Const(ConstValue::I32(delta)),
        stride: prefix_stride,
        element: prefix_element,
    };
    if inner_offset != 0 {
        rewritten = Place::Index {
            base: Box::new(rewritten),
            index: Operand::Const(ConstValue::I32(inner_offset)),
            stride: inner_stride,
            element: inner_element,
        };
    }
    Some((delta, rewritten))
}

fn prefix_delta(
    normalized_base: &Place,
    candidate_base: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    prefix_offsets: &HashMap<LocalId, PrefixOffset>,
) -> Option<(i32, usize, ScalarType)> {
    let Place::Index {
        base: normalized_outer,
        index: normalized_prefix,
        stride: normalized_stride,
        element: normalized_element,
    } = normalized_base
    else {
        return None;
    };
    let Place::Index {
        base: candidate_outer,
        index: candidate_prefix,
        stride: candidate_stride,
        element: candidate_element,
    } = candidate_base
    else {
        return None;
    };
    if normalized_outer != candidate_outer
        || normalized_stride != candidate_stride
        || normalized_element != candidate_element
    {
        return None;
    }
    let normalized_offset =
        prefix_offset_operand(normalized_prefix, induction, def_counts, prefix_offsets)?;
    let candidate_offset =
        prefix_offset_operand(candidate_prefix, induction, def_counts, prefix_offsets)?;
    if normalized_offset.base != candidate_offset.base {
        return None;
    }
    Some((
        normalized_offset
            .offset
            .checked_sub(candidate_offset.offset)?,
        *normalized_stride,
        *normalized_element,
    ))
}
