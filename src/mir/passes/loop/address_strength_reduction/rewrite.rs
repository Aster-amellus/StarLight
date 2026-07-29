use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::{Cfg, DominatorTree, NaturalLoop};
use crate::mir::core::expr::copy_local;
use crate::mir::core::loop_facts::loop_local_def_counts;
use crate::mir::core::visit::visit_statement_use_locals;
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType, Operand, Place,
    Rvalue, Statement, Terminator,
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

const RV64_MEMORY_IMMEDIATE_MIN: i64 = -2048;
const RV64_MEMORY_IMMEDIATE_MAX: i64 = 2047;
const MAX_RETAINED_ADDRESS_CURSORS: usize = 4;

pub(super) struct RewriteStats {
    pub candidates_applied: usize,
    pub coalesced: usize,
    pub mixed_candidates_dropped: usize,
    pub mixed_candidates_retained: usize,
    pub paired_candidates_retained: usize,
    pub streaming_store_candidates_retained: usize,
    pub shadowed_cursor_candidates_pruned: usize,
}

struct PreparedCandidates {
    retained: Vec<Candidate>,
    coalesced_targets: BTreeMap<Place, Place>,
    shadowed_cursor_candidates_pruned: usize,
}

struct RewriteContext<'a> {
    candidates: &'a BTreeMap<Place, Candidate>,
    coalesced_candidates: &'a BTreeMap<Place, Candidate>,
    induction: LocalId,
    affine_defs: &'a HashMap<LocalId, AffineIndex>,
    def_counts: &'a HashMap<LocalId, usize>,
    prefix_offsets: &'a HashMap<LocalId, PrefixOffset>,
    seed_prefix_offsets: &'a HashMap<LocalId, PrefixOffset>,
}

pub(super) fn apply(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    cfg: &Cfg,
    dom: &DominatorTree,
    plan: AddressStrengthReductionPlan,
) -> Result<RewriteStats, CompileError> {
    let seed_prefix_offsets = collect_seed_prefix_offsets(
        function,
        plan.preheader,
        plan.induction.local,
        &plan.def_counts,
        cfg,
        dom,
    )?;
    let prefix_offsets = collect_prefix_offsets(
        function,
        natural_loop,
        plan.preheader,
        plan.induction.local,
        &plan.def_counts,
    );
    let admitted_candidates = plan.candidates;
    let mut prepared = prepare_candidates(
        function,
        natural_loop,
        plan.induction.local,
        &plan.affine_defs,
        &plan.def_counts,
        &prefix_offsets,
        &seed_prefix_offsets,
        admitted_candidates.clone(),
    )?;
    let mut mixed_candidates_dropped = 0;
    if prepared.retained.len() > MAX_RETAINED_ADDRESS_CURSORS
        && prepared
            .retained
            .iter()
            .any(|candidate| candidate.admitted_as_mixed_cowalk)
    {
        // PERF: Profitability is decided on raw Place keys, but adjacent lanes
        // can later share one cursor through an imm12 prefix offset. Gate the
        // optional mixed cohort on the number of cursors that actually remain
        // after that coalescing. The paired cohort is admitted only when
        // the raw candidate count is already at most four, so it cannot reach
        // this post-coalescing overflow path.
        mixed_candidates_dropped = admitted_candidates
            .iter()
            .filter(|candidate| candidate.admitted_as_mixed_cowalk)
            .count();
        prepared = prepare_candidates(
            function,
            natural_loop,
            plan.induction.local,
            &plan.affine_defs,
            &plan.def_counts,
            &prefix_offsets,
            &seed_prefix_offsets,
            admitted_candidates
                .iter()
                .filter(|candidate| !candidate.admitted_as_mixed_cowalk)
                .cloned()
                .collect(),
        )?;
    }
    let mut candidates = prepared.retained;
    let coalesced_targets = prepared.coalesced_targets;
    let mixed_candidates_retained = candidates
        .iter()
        .filter(|candidate| candidate.admitted_as_mixed_cowalk)
        .count();
    let paired_candidates_retained = candidates
        .iter()
        .filter(|candidate| candidate.admitted_as_paired_cowalk)
        .count();
    let streaming_store_candidates_retained = candidates
        .iter()
        .filter(|candidate| candidate.admitted_as_streaming_store)
        .count();
    for candidate in &mut candidates {
        candidate.ptr = function.locals.push(LocalDecl {
            name: Some("idx.ptr".to_string()),
            ty: MirType::Pointer {
                pointee: candidate.element,
            },
            object: None,
            kind: LocalKind::Temp,
        });
    }
    let by_key = candidates
        .iter()
        .map(|candidate| (candidate.target.clone(), candidate.clone()))
        .collect::<BTreeMap<_, _>>();
    let coalesced_by_key = map_coalesced_candidates(&by_key, &coalesced_targets)?;
    let coalesced = coalesced_by_key.len();
    let candidates_applied = candidates.len() + coalesced;
    let preheader_block = function
        .blocks
        .get_mut(plan.preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid loop preheader"))?;
    for candidate in &candidates {
        preheader_block.statements.push(Statement::Assign {
            place: Place::Local(candidate.ptr),
            rvalue: Rvalue::AddressOf(candidate.target.clone()),
        });
    }

    {
        let rewrite_ctx = RewriteContext {
            candidates: &by_key,
            coalesced_candidates: &coalesced_by_key,
            induction: plan.induction.local,
            affine_defs: &plan.affine_defs,
            def_counts: &plan.def_counts,
            prefix_offsets: &prefix_offsets,
            seed_prefix_offsets: &seed_prefix_offsets,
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

    let latch_id = natural_loop
        .unique_latch()
        .ok_or_else(|| CompileError::new("loop does not have a unique latch"))?;
    let latch = function
        .blocks
        .get_mut(latch_id)
        .ok_or_else(|| CompileError::new("internal error: invalid loop latch"))?;
    for candidate in &candidates {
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
    Ok(RewriteStats {
        candidates_applied,
        coalesced,
        mixed_candidates_dropped,
        mixed_candidates_retained,
        paired_candidates_retained,
        streaming_store_candidates_retained,
        shadowed_cursor_candidates_pruned: prepared.shadowed_cursor_candidates_pruned,
    })
}

#[allow(clippy::too_many_arguments)]
fn prepare_candidates(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    def_counts: &HashMap<LocalId, usize>,
    prefix_offsets: &HashMap<LocalId, PrefixOffset>,
    seed_prefix_offsets: &HashMap<LocalId, PrefixOffset>,
    admitted: Vec<Candidate>,
) -> Result<PreparedCandidates, CompileError> {
    let (mut retained, mut coalesced_targets) =
        coalesce_constant_prefix_candidates(admitted, induction, def_counts, seed_prefix_offsets);
    let retained_before_pruning = retained.len();

    // PERF: Candidate collection visits both a nested place and its indexed
    // base. If the full place becomes a cursor, rewriting stops there and the
    // parent cursor is dead (for example, A[k] underneath A[k][j]). Predict the
    // exact rewrite on cloned statements so those shadowed parents neither
    // consume registers nor incorrectly reject one useful mixed co-walker.
    let first_synthetic = function.locals.next_id().raw();
    for (offset, candidate) in retained.iter_mut().enumerate() {
        let offset = u32::try_from(offset).map_err(|_| {
            CompileError::new("internal error: too many address-strength candidates")
        })?;
        let raw = first_synthetic
            .checked_add(offset)
            .ok_or_else(|| CompileError::new("internal error: address cursor local id overflow"))?;
        candidate.ptr = LocalId::from_raw(raw);
    }
    let by_key = retained
        .iter()
        .map(|candidate| (candidate.target.clone(), candidate.clone()))
        .collect::<BTreeMap<_, _>>();
    let coalesced_by_key = map_coalesced_candidates(&by_key, &coalesced_targets)?;
    let rewrite_ctx = RewriteContext {
        candidates: &by_key,
        coalesced_candidates: &coalesced_by_key,
        induction,
        affine_defs,
        def_counts,
        prefix_offsets,
        seed_prefix_offsets,
    };
    let candidate_ptrs = retained
        .iter()
        .map(|candidate| candidate.ptr)
        .collect::<HashSet<_>>();
    let mut used_ptrs = HashSet::new();
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            let mut rewritten = statement.clone();
            rewrite_statement_places(&mut rewritten, &rewrite_ctx);
            visit_statement_use_locals(&rewritten, &mut |local| {
                if candidate_ptrs.contains(&local) {
                    used_ptrs.insert(local);
                }
            });
        }
    }
    retained.retain(|candidate| used_ptrs.contains(&candidate.ptr));
    let retained_targets = retained
        .iter()
        .map(|candidate| candidate.target.clone())
        .collect::<BTreeSet<_>>();
    coalesced_targets.retain(|_, anchor| retained_targets.contains(anchor));

    Ok(PreparedCandidates {
        shadowed_cursor_candidates_pruned: retained_before_pruning.saturating_sub(retained.len()),
        retained,
        coalesced_targets,
    })
}

fn map_coalesced_candidates(
    by_key: &BTreeMap<Place, Candidate>,
    coalesced_targets: &BTreeMap<Place, Place>,
) -> Result<BTreeMap<Place, Candidate>, CompileError> {
    let mut coalesced_by_key = BTreeMap::new();
    for (removed, anchor) in coalesced_targets {
        let Some(anchor) = by_key.get(anchor).cloned() else {
            return Err(CompileError::new(
                "internal error: coalesced address cursor lost its retained anchor",
            ));
        };
        coalesced_by_key.insert(removed.clone(), anchor);
    }
    Ok(coalesced_by_key)
}

fn coalesce_constant_prefix_candidates(
    candidates: Vec<Candidate>,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    prefix_offsets: &HashMap<LocalId, PrefixOffset>,
) -> (Vec<Candidate>, BTreeMap<Place, Place>) {
    let mut retained = Vec::<Candidate>::new();
    let mut coalesced = BTreeMap::new();

    for candidate in candidates {
        let reusable_anchor = retained.iter().find(|anchor| {
            rewrite_with_candidate_prefix_offset(
                &candidate.target,
                anchor,
                0,
                candidate.stride,
                candidate.element,
                induction,
                def_counts,
                prefix_offsets,
            )
            .is_some()
        });
        if let Some(anchor) = reusable_anchor {
            // PERF: An adjacent row/column stream with the same dynamic
            // induction can use the retained cursor plus an imm12 offset. This
            // removes one loop-carried pointer, one preheader seed, and one
            // latch update without changing memory order or load count. Record
            // the exact anchor so rewriting cannot later select a weaker fact.
            coalesced.insert(candidate.target, anchor.target.clone());
        } else {
            retained.push(candidate);
        }
    }

    (retained, coalesced)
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
        let (inner_stride, inner_element) = match place {
            Place::Index {
                stride, element, ..
            } => (*stride, *element),
            Place::Local(_) | Place::Global(_) | Place::Deref(_) => return,
        };
        if let Some(rewritten) =
            rewrite_coalesced_candidate(&normalized, 0, inner_stride, inner_element, ctx)
        {
            *place = rewritten;
            return;
        }
        if let Some(rewritten) = rewrite_via_constant_prefix_offset(
            &normalized,
            ctx.candidates,
            0,
            inner_stride,
            inner_element,
            ctx.induction,
            ctx.def_counts,
            ctx.seed_prefix_offsets,
        ) {
            // Try the full nested address before recursively reducing its base.
            // Once A[k][j + 1] becomes a cursor for A[k][0] plus dynamic j,
            // the constant relationship to the A[k][j] cursor is no longer
            // visible and the backend must rebuild the suffix every trip.
            *place = rewritten;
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
            } else if let Some(rewritten) =
                rewrite_coalesced_candidate(&normalized, affine.offset, *stride, *element, ctx)
            {
                *place = rewritten;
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

fn rewrite_coalesced_candidate(
    normalized: &Place,
    inner_offset: i32,
    inner_stride: usize,
    inner_element: ScalarType,
    ctx: &RewriteContext<'_>,
) -> Option<Place> {
    let anchor = ctx.coalesced_candidates.get(normalized)?;
    rewrite_with_candidate_prefix_offset(
        normalized,
        anchor,
        inner_offset,
        inner_stride,
        inner_element,
        ctx.induction,
        ctx.def_counts,
        ctx.seed_prefix_offsets,
    )
    .map(|(_, place)| place)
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

// Cursor deletion needs a relation that is true at the preheader seed point,
// not merely a definition in some dominating block. Scan only the preheader and
// its unique direct predecessor in execution order, killing a relation whenever
// either its destination or root value changes before the seed is appended.
fn collect_seed_prefix_offsets(
    function: &MirFunction,
    preheader: BasicBlockId,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    cfg: &Cfg,
    dom: &DominatorTree,
) -> Result<HashMap<LocalId, PrefixOffset>, CompileError> {
    let all_blocks = function.blocks.iter().map(|(block, _)| block).collect();
    let function_def_counts = loop_local_def_counts(function, &all_blocks)?;
    let mut block_ids = Vec::with_capacity(2);
    if let [predecessor] = cfg.predecessors(preheader) {
        if *predecessor != preheader && dom.dominates(*predecessor, preheader) {
            block_ids.push(*predecessor);
        }
    }
    block_ids.push(preheader);

    let mut offsets = HashMap::new();
    for block_id in block_ids {
        let Some(block) = function.blocks.get(block_id) else {
            continue;
        };
        for statement in &block.statements {
            let defined = match statement {
                Statement::Assign {
                    place: Place::Local(local),
                    ..
                }
                | Statement::ZeroInit {
                    place: Place::Local(local),
                    ..
                } => Some(*local),
                Statement::Assign { .. } | Statement::ZeroInit { .. } | Statement::Store { .. } => {
                    None
                }
            };
            let Some(local) = defined else {
                continue;
            };
            invalidate_prefix_offset(local, &mut offsets);
            let Statement::Assign { rvalue, .. } = statement else {
                continue;
            };
            if function_def_counts.get(&local).copied() != Some(1)
                || function
                    .locals
                    .get(local)
                    .is_none_or(|decl| decl.kind != LocalKind::Temp)
            {
                continue;
            }
            let Some(offset) = prefix_offset_rvalue(rvalue, induction, def_counts, &offsets) else {
                continue;
            };
            if offset.base != local {
                offsets.insert(local, offset);
            }
        }
        if block_id != preheader {
            if let Terminator::Call {
                destination: Some(Place::Local(local)),
                ..
            } = &block.terminator
            {
                invalidate_prefix_offset(*local, &mut offsets);
            }
        }
    }
    Ok(offsets)
}

fn invalidate_prefix_offset(local: LocalId, offsets: &mut HashMap<LocalId, PrefixOffset>) {
    offsets.remove(&local);
    offsets.retain(|_, offset| offset.base != local);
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
    let byte_stride = i64::try_from(prefix_stride).ok()?;
    let byte_offset = i64::from(delta)
        .checked_mul(byte_stride)?
        .checked_mul(scalar_size_bytes(prefix_element))?;
    if !(RV64_MEMORY_IMMEDIATE_MIN..=RV64_MEMORY_IMMEDIATE_MAX).contains(&byte_offset) {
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

fn scalar_size_bytes(element: ScalarType) -> i64 {
    match element {
        ScalarType::I32 | ScalarType::F32 => 4,
    }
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
