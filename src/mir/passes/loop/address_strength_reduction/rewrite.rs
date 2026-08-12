use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::affine::{AffineExpr, AffineResolver};
use crate::mir::analysis::{Cfg, DominatorTree, NaturalLoop};
use crate::mir::core::expr::{binary_i32, copy_local};
use crate::mir::core::loop_facts::loop_local_def_counts;
use crate::mir::core::visit::{visit_statement_place_roots_mut, visit_statement_use_locals};
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType, Operand, Place, Rvalue,
    Statement,
};

use super::affine_index::AffineIndex;
use super::candidate::{
    AffineAddressStream, Candidate, CursorAdmission, Induction, RuntimeStrideStream,
    normalized_address_stream,
};

pub(super) struct AddressStrengthReductionPlan {
    pub preheader: BasicBlockId,
    pub induction: Induction,
    pub affine_defs: HashMap<LocalId, AffineIndex>,
    pub def_counts: HashMap<LocalId, usize>,
    pub address_unstable: HashSet<LocalId>,
    pub candidates: Vec<Candidate>,
}

type PrefixOffsets = HashMap<LocalId, AffineExpr>;

const RV64_MEMORY_IMMEDIATE_MIN: i64 = -2048;
const RV64_MEMORY_IMMEDIATE_MAX: i64 = 2047;
const MAX_RETAINED_ADDRESS_CURSORS: usize = 4;

pub(super) struct RewriteStats {
    pub candidates_applied: usize,
    pub coalesced: usize,
    pub mixed_candidates_dropped: usize,
    pub mixed_candidates_retained: usize,
    pub grouped_candidates_retained: usize,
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
    address_unstable: &'a HashSet<LocalId>,
    prefix_offsets: &'a PrefixOffsets,
    seed_prefix_offsets: &'a PrefixOffsets,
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
        dom,
    )?;
    let admitted_candidates = plan.candidates;
    let mut prepared = prepare_candidates(
        function,
        natural_loop,
        plan.induction.local,
        &plan.affine_defs,
        &plan.def_counts,
        &plan.address_unstable,
        &prefix_offsets,
        &seed_prefix_offsets,
        admitted_candidates.clone(),
    )?;
    let mut mixed_candidates_dropped = 0;
    if prepared.retained.len() > MAX_RETAINED_ADDRESS_CURSORS
        && prepared
            .retained
            .iter()
            .any(|candidate| candidate.admission == CursorAdmission::MixedCowalk)
    {
        // PERF: Profitability is decided on raw Place keys, but adjacent lanes
        // can later share one cursor through an imm12 prefix offset. Gate the
        // optional mixed cohort on the number of cursors that actually remain
        // after that coalescing. The grouped cohort is admitted only when
        // the raw candidate count is already at most four, so it cannot reach
        // this post-coalescing overflow path.
        mixed_candidates_dropped = admitted_candidates
            .iter()
            .filter(|candidate| candidate.admission == CursorAdmission::MixedCowalk)
            .count();
        prepared = prepare_candidates(
            function,
            natural_loop,
            plan.induction.local,
            &plan.affine_defs,
            &plan.def_counts,
            &plan.address_unstable,
            &prefix_offsets,
            &seed_prefix_offsets,
            admitted_candidates
                .iter()
                .filter(|candidate| candidate.admission != CursorAdmission::MixedCowalk)
                .cloned()
                .collect(),
        )?;
    }
    let mut candidates = prepared.retained;
    let coalesced_targets = prepared.coalesced_targets;
    let mixed_candidates_retained = candidates
        .iter()
        .filter(|candidate| candidate.admission == CursorAdmission::MixedCowalk)
        .count();
    let grouped_candidates_retained = candidates
        .iter()
        .filter(|candidate| candidate.admission == CursorAdmission::GroupedCowalk)
        .count();
    let streaming_store_candidates_retained = candidates
        .iter()
        .filter(|candidate| candidate.admission == CursorAdmission::StreamingStore)
        .count();
    for candidate in &mut candidates {
        candidate.ptr = match (candidate.admission, candidate.address_result) {
            (CursorAdmission::GroupedCowalk, Some(address_result)) => address_result,
            _ => function.push_named_temp(
                "idx.ptr",
                MirType::Pointer {
                    pointee: candidate.element,
                },
            ),
        };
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
            address_unstable: &plan.address_unstable,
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
    let has_full_lane_cohort = candidates
        .iter()
        .filter(|candidate| candidate.admission == CursorAdmission::GroupedCowalk)
        .count()
        == MAX_RETAINED_ADDRESS_CURSORS;
    for candidate in &candidates {
        let update = Statement::Assign {
            place: Place::Local(candidate.ptr),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Deref(candidate.ptr)),
                index: Operand::Const(ConstValue::I32(plan.induction.step)),
                stride: candidate.stride,
                element: candidate.element,
            }),
        };
        // PERF: A full pressure-gated lane cohort otherwise places four
        // independent pointer adds together at the latch end. Reused address
        // results add no new live values, so overlap their updates with later
        // lane work. Synthetic cursors retain the established latch schedule.
        let insert_at = if has_full_lane_cohort && candidate.address_result.is_some() {
            latch
                .statements
                .iter()
                .rposition(|statement| {
                    let mut uses_cursor = false;
                    visit_statement_use_locals(statement, &mut |local| {
                        uses_cursor |= local == candidate.ptr;
                    });
                    uses_cursor
                })
                .map_or(latch.statements.len(), |index| index + 1)
        } else {
            latch.statements.len()
        };
        latch.statements.insert(insert_at, update);
    }
    Ok(RewriteStats {
        candidates_applied,
        coalesced,
        mixed_candidates_dropped,
        mixed_candidates_retained,
        grouped_candidates_retained,
        streaming_store_candidates_retained,
        shadowed_cursor_candidates_pruned: prepared.shadowed_cursor_candidates_pruned,
    })
}

pub(super) fn apply_runtime_stride(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    preheader: BasicBlockId,
    induction: LocalId,
    streams: Vec<RuntimeStrideStream>,
) -> Result<usize, CompileError> {
    let Some(latch) = natural_loop.unique_latch() else {
        return Ok(0);
    };
    let cursors = streams
        .into_iter()
        .map(|stream| {
            let ptr = function.push_named_temp(
                "idx.runtime.ptr",
                MirType::Pointer {
                    pointee: stream.element,
                },
            );
            (stream, ptr)
        })
        .collect::<Vec<_>>();

    let mut seeds = Vec::new();
    for (stream, ptr) in &cursors {
        let scaled = function.push_named_temp("idx.runtime.scale", MirType::I32);
        seeds.push(Statement::Assign {
            place: Place::Local(scaled),
            rvalue: binary_i32(
                MirBinaryOp::Mul,
                copy_local(induction),
                stream.scale.clone(),
            ),
        });
        let index = if let Some(prefix) = &stream.prefix {
            let index = function.push_named_temp("idx.runtime.index", MirType::I32);
            seeds.push(Statement::Assign {
                place: Place::Local(index),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(scaled), prefix.clone()),
            });
            copy_local(index)
        } else {
            copy_local(scaled)
        };
        seeds.push(Statement::Assign {
            place: Place::Local(*ptr),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(stream.base.clone()),
                index,
                stride: stream.stride,
                element: stream.element,
            }),
        });
    }
    function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid runtime-stride preheader"))?
        .statements
        .extend(seeds);

    let pointers = cursors
        .iter()
        .map(|(stream, ptr)| (stream.target.clone(), *ptr))
        .collect::<BTreeMap<_, _>>();
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for statement in &mut block.statements {
            visit_statement_place_roots_mut(statement, &mut |place, _| {
                rewrite_exact_place(place, &pointers);
            });
        }
    }

    let block = function
        .blocks
        .get_mut(latch)
        .ok_or_else(|| CompileError::new("internal error: invalid runtime-stride latch"))?;
    for (stream, ptr) in &cursors {
        block.statements.push(Statement::Assign {
            place: Place::Local(*ptr),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Deref(*ptr)),
                index: stream.scale.clone(),
                stride: stream.stride,
                element: stream.element,
            }),
        });
    }
    Ok(cursors.len())
}

fn rewrite_exact_place(place: &mut Place, pointers: &BTreeMap<Place, LocalId>) {
    if let Some(ptr) = pointers.get(place) {
        *place = Place::Deref(*ptr);
    } else if let Place::Index { base, index, .. } = place {
        rewrite_exact_place(base, pointers);
        if let Operand::Copy(place) | Operand::Move(place) = index {
            rewrite_exact_place(place, pointers);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_candidates(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    def_counts: &HashMap<LocalId, usize>,
    address_unstable: &HashSet<LocalId>,
    prefix_offsets: &PrefixOffsets,
    seed_prefix_offsets: &PrefixOffsets,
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
        address_unstable,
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
    prefix_offsets: &PrefixOffsets,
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
    visit_statement_place_roots_mut(statement, &mut |place, _| rewrite_place(place, ctx));
}

fn rewrite_operand(operand: &mut Operand, ctx: &RewriteContext<'_>) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        rewrite_place(place, ctx);
    }
}

fn rewrite_place(place: &mut Place, ctx: &RewriteContext<'_>) {
    // Related non-candidate places may reuse an admitted cursor only under the
    // same scalar-address invariance proof used during candidate admission.
    let stream = normalized_address_stream(
        place,
        ctx.induction,
        ctx.def_counts,
        ctx.affine_defs,
        ctx.address_unstable,
    );
    if let Some(stream) = stream.as_ref() {
        if stream.nested_prefixed {
            if let Some(rewritten) = rewritten_address_stream(stream, ctx, ctx.seed_prefix_offsets)
            {
                *place = rewritten;
                return;
            }
        }
    }

    match place {
        Place::Index { base, index, .. } => {
            rewrite_place(base, ctx);
            rewrite_operand(index, ctx);
            if let Some(stream) = normalized_address_stream(
                place,
                ctx.induction,
                ctx.def_counts,
                ctx.affine_defs,
                ctx.address_unstable,
            ) {
                if let Some(rewritten) = rewritten_address_stream(&stream, ctx, ctx.prefix_offsets)
                {
                    *place = rewritten;
                }
            }
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
    }
}

fn rewritten_address_stream(
    stream: &AffineAddressStream,
    ctx: &RewriteContext<'_>,
    prefix_offsets: &PrefixOffsets,
) -> Option<Place> {
    if let Some(candidate) = ctx.candidates.get(&stream.target) {
        return Some(if stream.residual_offset == 0 {
            Place::Deref(candidate.ptr)
        } else {
            Place::Index {
                base: Box::new(Place::Deref(candidate.ptr)),
                index: Operand::Const(ConstValue::I32(stream.residual_offset)),
                stride: stream.residual_stride,
                element: stream.element,
            }
        });
    }
    if let Some(rewritten) = rewrite_coalesced_candidate(
        &stream.target,
        stream.residual_offset,
        stream.residual_stride,
        stream.element,
        ctx,
    ) {
        return Some(rewritten);
    }
    rewrite_via_constant_prefix_offset(
        &stream.target,
        ctx.candidates,
        stream.residual_offset,
        stream.residual_stride,
        stream.element,
        ctx.induction,
        ctx.def_counts,
        prefix_offsets,
    )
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
) -> Result<PrefixOffsets, CompileError> {
    let mut block_ids = Vec::with_capacity(2);
    if let [predecessor] = cfg.predecessors(preheader) {
        if *predecessor != preheader && dom.dominates(*predecessor, preheader) {
            block_ids.push(*predecessor);
        }
    }
    block_ids.push(preheader);
    collect_resolved_prefix_offsets(
        function,
        dom,
        &block_ids,
        Some(preheader),
        induction,
        def_counts,
    )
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
    dom: &DominatorTree,
) -> Result<PrefixOffsets, CompileError> {
    let mut block_ids = vec![preheader];
    block_ids.extend(natural_loop.blocks.iter().copied());
    block_ids.sort_by_key(|block| block.raw());
    block_ids.dedup();
    collect_resolved_prefix_offsets(function, dom, &block_ids, None, induction, def_counts)
}

/// Resolves affine `root + constant` relations at the boundary where they are
/// consumed. Locals defined outside `block_ids` are symbolic roots; locals
/// defined in the region must have one dominating scalar definition.
fn collect_resolved_prefix_offsets(
    function: &MirFunction,
    dom: &DominatorTree,
    block_ids: &[BasicBlockId],
    common_boundary: Option<BasicBlockId>,
    induction: LocalId,
    forbidden_roots: &HashMap<LocalId, usize>,
) -> Result<PrefixOffsets, CompileError> {
    let scoped_blocks = block_ids.iter().copied().collect::<HashSet<_>>();
    let scoped_def_counts = loop_local_def_counts(function, &scoped_blocks)?;
    let variables = function
        .locals
        .iter()
        .filter_map(|(local, _)| {
            (local != induction
                && (common_boundary.is_none() || !scoped_def_counts.contains_key(&local))
                && !forbidden_roots.contains_key(&local))
            .then_some(local)
        })
        .collect::<Vec<_>>();
    let mut offsets = HashMap::new();
    for block_id in block_ids {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            else {
                continue;
            };
            if scoped_def_counts.get(local).copied() != Some(1)
                || function
                    .locals
                    .get(*local)
                    .is_none_or(|decl| decl.kind != LocalKind::Temp)
            {
                continue;
            }
            let boundary = common_boundary.unwrap_or(*block_id);
            let Some(expression) = AffineResolver::at_block_end(function, dom, boundary)
                .and_then(|resolver| resolver.resolve_operand(&copy_local(*local), &variables))
            else {
                continue;
            };
            let Some((base, offset)) = expression.unit_local_with_offset() else {
                continue;
            };
            if base != *local && i32::try_from(offset).is_ok() {
                offsets.insert(*local, expression);
            }
        }
    }
    Ok(offsets)
}

fn prefix_offset_operand(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    offsets: &PrefixOffsets,
) -> Option<AffineExpr> {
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
        return Some(offset.clone());
    }
    (!def_counts.contains_key(local)).then_some(AffineExpr::term(*local, 1))
}

fn rewrite_via_constant_prefix_offset(
    normalized: &Place,
    candidates: &BTreeMap<Place, Candidate>,
    inner_offset: i32,
    inner_stride: usize,
    inner_element: ScalarType,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    prefix_offsets: &PrefixOffsets,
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
    prefix_offsets: &PrefixOffsets,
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
    prefix_offsets: &PrefixOffsets,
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
    let delta = normalized_offset.sub(candidate_offset);
    if !delta.is_constant() || delta.overflowed() {
        return None;
    }
    Some((
        i32::try_from(delta.constant_value()).ok()?,
        *normalized_stride,
        *normalized_element,
    ))
}
