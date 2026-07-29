use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::hir::ScalarType;
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{DominatorTree, NaturalLoop};
use crate::mir::core::expr::copy_local;
use crate::mir::{LocalId, MirFunction, Operand, Place, Rvalue, Statement};

use super::affine_index::{
    AffineIndex, affine_operand, base_is_loop_invariant, prefixed_base_place,
};
#[derive(Debug, Clone, Copy)]
pub(super) struct Induction {
    pub local: LocalId,
    pub step: i32,
}

#[derive(Debug, Clone)]
pub(super) struct Candidate {
    pub target: Place,
    pub ptr: LocalId,
    pub stride: usize,
    pub element: ScalarType,
    pub use_count: usize,
    /// True only when this stream needs the mixed co-walk profitability rule.
    /// The rewrite stage uses it to enforce the cursor cap after coalescing.
    pub admitted_as_mixed_cowalk: bool,
    /// True only when two single-use nested streams are profitable together.
    /// Keeping this separate preserves useful rejection/pressure diagnostics.
    pub admitted_as_paired_cowalk: bool,
    /// True only for one dynamic unit-stride store admitted under loop reentry.
    /// The caller pressure-gates this optional cursor independently.
    pub admitted_as_streaming_store: bool,
    // PERF: Affine-prefix canonicalization can synthesize a nested target for
    // a flat source access. Preserve source shape so that synthetic nesting
    // cannot qualify as the stronger mixed co-walk profitability anchor.
    source_has_nested_base: bool,
    write_count: usize,
    fill_write_count: usize,
}

pub(super) fn loop_inductions(scev: &ScevAnalysis, natural_loop: &NaturalLoop) -> Vec<Induction> {
    let Some(latch) = natural_loop.unique_latch() else {
        return Vec::new();
    };
    scev.loop_add_recs(natural_loop.header, latch)
        .map(|add_rec| Induction {
            local: add_rec.local,
            step: add_rec.step,
        })
        .collect()
}

pub(super) fn invalid_candidate_keys_after_induction_update(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) -> BTreeSet<Place> {
    let mut invalid = BTreeSet::new();
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        let mut induction_updated = false;
        for statement in &block.statements {
            let mut statement_candidates = BTreeMap::new();
            collect_statement_candidates(
                function,
                statement,
                induction,
                def_counts,
                affine_defs,
                &mut statement_candidates,
            );
            if induction_updated {
                invalid.extend(statement_candidates.into_keys());
            }
            if statement_defines_exact_local(statement, induction) {
                induction_updated = true;
            }
        }
    }
    invalid
}

fn statement_defines_exact_local(statement: &Statement, local: LocalId) -> bool {
    match statement {
        Statement::Assign {
            place: Place::Local(assigned),
            ..
        }
        | Statement::ZeroInit {
            place: Place::Local(assigned),
            ..
        } => *assigned == local,
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => false,
    }
}

pub(super) fn collect_candidates(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    invalid_keys: &BTreeSet<Place>,
    min_use_count: usize,
    allow_reentered_streaming_store: bool,
) -> Vec<Candidate> {
    let mut by_key = BTreeMap::<Place, Candidate>::new();
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in block.statements.clone() {
            collect_statement_candidates(
                function,
                &statement,
                induction,
                def_counts,
                affine_defs,
                &mut by_key,
            );
        }
    }
    let allow_single_use_candidates = min_use_count <= 1 && by_key.len() <= 4;
    let single_use_cowalk_count = by_key
        .values()
        .filter(|candidate| candidate_is_single_use_cowalk(candidate))
        .count();
    let allow_single_use_cowalk =
        min_use_count > 1 && (2..=4).contains(&single_use_cowalk_count) && by_key.len() <= 4;
    // The repeated-use cursor is the profitability anchor: it would be kept
    // even without the mixed cohort. The rewrite cursor cap and the caller's
    // pressure gate bound the optional live ranges.
    let has_repeated_use_cowalk_anchor = by_key.iter().any(|(key, candidate)| {
        // A post-update use invalidates the cursor before profitability is
        // considered. Such a candidate cannot anchor another recurrence that
        // would otherwise be admitted only as part of this mixed cohort.
        !invalid_keys.contains(key) && candidate_is_repeated_use_cowalk(candidate, min_use_count)
    });
    let has_strided_nested_anchor = by_key.iter().any(|(key, candidate)| {
        // A single-use nested stream with a non-unit stride already saves a
        // multi-instruction row-address rebuild, so it is profitable without
        // relying on the additional stride-one co-walker.
        !invalid_keys.contains(key)
            && profitable_single_use_nested_candidate(candidate)
            && candidate_has_nested_source_base(candidate)
    });
    let single_use_nested_cowalk_count = by_key
        .iter()
        .filter(|(key, candidate)| {
            !invalid_keys.contains(*key) && candidate_is_single_use_nested_cowalk(candidate)
        })
        .count();
    // PERF: A nested single-use stream currently costs four address ALU
    // instructions per inner-loop iteration on RV64GC. When either a repeated
    // cursor or an independently profitable strided row cursor already spans
    // that induction, a bounded cohort replaces each rebuild with one pointer
    // add. Raw keys can later coalesce through immediate offsets, so the
    // rewrite and pressure gates cap the retained cohort at four live cursors
    // instead of rejecting it before coalescing.
    let allow_single_use_mixed_cowalk = min_use_count > 1
        && (has_repeated_use_cowalk_anchor || has_strided_nested_anchor)
        && single_use_nested_cowalk_count > 0;
    // PERF: After invariant row bases are available, two nested stride-one
    // streams each cost an RV64GC scale-plus-add per iteration. Advancing two
    // cursors costs two addi instructions, so the exact pair saves two dynamic
    // address instructions while keeping live-pointer growth bounded. The
    // rewrite preserves access order and therefore needs no alias assumption.
    // Count only legality-surviving keys so an invalid second stream cannot
    // accidentally admit the remaining stream as a singleton.
    let allow_single_use_paired_cowalk =
        min_use_count > 1 && single_use_nested_cowalk_count == 2 && by_key.len() <= 4;
    // PERF: A lone flat `base[i] = dynamic_value` store still rebuilds a
    // scale-plus-add address every iteration. Under safe preheader reentry, a
    // single cursor replaces that rebuild with one pointer add. Requiring the
    // only raw affine candidate to be this store caps live-range growth at one
    // register and prevents the exception from admitting read cohorts.
    let allow_single_use_streaming_store = allow_reentered_streaming_store
        && min_use_count > 1
        && by_key.len() == 1
        && by_key.iter().all(|(key, candidate)| {
            !invalid_keys.contains(key) && profitable_single_use_streaming_store(candidate)
        });
    by_key
        .into_iter()
        .filter_map(|(key, mut candidate)| {
            let profitable_single_use =
                min_use_count > 1 && profitable_single_use_nested_candidate(&candidate);
            let profitable_cowalk_single_use =
                allow_single_use_cowalk && candidate_is_single_use_cowalk(&candidate);
            let profitable_mixed_cowalk_single_use =
                allow_single_use_mixed_cowalk && candidate_is_single_use_nested_cowalk(&candidate);
            let profitable_paired_cowalk_single_use =
                allow_single_use_paired_cowalk && candidate_is_single_use_nested_cowalk(&candidate);
            let profitable_store_single_use =
                min_use_count > 1 && profitable_single_use_store_candidate(&candidate);
            let profitable_streaming_store_single_use = allow_single_use_streaming_store
                && profitable_single_use_streaming_store(&candidate);
            let accepted_without_optional_cowalk = !invalid_keys.contains(&key)
                && (candidate.use_count >= min_use_count
                    || profitable_single_use
                    || profitable_cowalk_single_use
                    || profitable_store_single_use)
                && (allow_single_use_candidates
                    || candidate.use_count >= 2
                    || profitable_single_use
                    || profitable_cowalk_single_use
                    || profitable_store_single_use);
            let accepted = !invalid_keys.contains(&key)
                && (candidate.use_count >= min_use_count
                    || profitable_single_use
                    || profitable_cowalk_single_use
                    || profitable_mixed_cowalk_single_use
                    || profitable_paired_cowalk_single_use
                    || profitable_streaming_store_single_use
                    || profitable_store_single_use)
                && (allow_single_use_candidates
                    || candidate.use_count >= 2
                    || profitable_single_use
                    || profitable_cowalk_single_use
                    || profitable_mixed_cowalk_single_use
                    || profitable_paired_cowalk_single_use
                    || profitable_streaming_store_single_use
                    || profitable_store_single_use);
            if !accepted {
                return None;
            }
            candidate.admitted_as_mixed_cowalk =
                !accepted_without_optional_cowalk && profitable_mixed_cowalk_single_use;
            candidate.admitted_as_paired_cowalk =
                !accepted_without_optional_cowalk && profitable_paired_cowalk_single_use;
            candidate.admitted_as_streaming_store =
                !accepted_without_optional_cowalk && profitable_streaming_store_single_use;
            Some(candidate)
        })
        .collect()
}

/// Proves that the optional single-store cursor advances only on iterations
/// that execute its store. A conditional store can save an address on one path
/// while still paying the cursor increment on every latch path, so dominance
/// of the latch is part of this profitability contract.
pub(super) fn candidate_must_execute(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    dom: &DominatorTree,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    candidate: &Candidate,
) -> bool {
    let Some(latch) = natural_loop.unique_latch() else {
        return false;
    };
    let mut found = false;
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        let mut block_candidates = BTreeMap::new();
        for statement in &block.statements {
            collect_statement_candidates(
                function,
                statement,
                induction,
                def_counts,
                affine_defs,
                &mut block_candidates,
            );
        }
        if block_candidates.contains_key(&candidate.target) {
            found = true;
            if !dom.dominates(*block_id, latch) {
                return false;
            }
        }
    }
    found
}

fn collect_statement_candidates(
    function: &MirFunction,
    statement: &Statement,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    out: &mut BTreeMap<Place, Candidate>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            let fill_write = rvalue_is_loop_invariant(rvalue, induction, def_counts);
            collect_place_candidates(
                function,
                place,
                induction,
                def_counts,
                affine_defs,
                true,
                fill_write,
                out,
            );
            collect_rvalue_candidates(function, rvalue, induction, def_counts, affine_defs, out);
        }
        Statement::Store { address, value, .. } => {
            collect_operand_candidates(function, address, induction, def_counts, affine_defs, out);
            collect_operand_candidates(function, value, induction, def_counts, affine_defs, out);
        }
        Statement::ZeroInit { place, .. } => {
            collect_place_candidates(
                function,
                place,
                induction,
                def_counts,
                affine_defs,
                true,
                true,
                out,
            );
        }
    }
}

fn collect_rvalue_candidates(
    function: &MirFunction,
    rvalue: &Rvalue,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    out: &mut BTreeMap<Place, Candidate>,
) {
    match rvalue {
        Rvalue::Use(operand) => {
            collect_operand_candidates(function, operand, induction, def_counts, affine_defs, out);
        }
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            collect_operand_candidates(function, arg, induction, def_counts, affine_defs, out);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_candidates(function, lhs, induction, def_counts, affine_defs, out);
            collect_operand_candidates(function, rhs, induction, def_counts, affine_defs, out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            collect_place_candidates(
                function,
                place,
                induction,
                def_counts,
                affine_defs,
                false,
                false,
                out,
            );
        }
    }
}

fn collect_operand_candidates(
    function: &MirFunction,
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    out: &mut BTreeMap<Place, Candidate>,
) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        collect_place_candidates(
            function,
            place,
            induction,
            def_counts,
            affine_defs,
            false,
            false,
            out,
        );
    }
}

fn collect_place_candidates(
    function: &MirFunction,
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    is_write: bool,
    is_fill_write: bool,
    out: &mut BTreeMap<Place, Candidate>,
) {
    if let Some((target, stride, element, _)) =
        candidate_target(function, place, induction, def_counts, affine_defs)
    {
        let source_has_nested_base = place_has_nested_index_base(place);
        let candidate = out.entry(target.clone()).or_insert(Candidate {
            target,
            ptr: LocalId::from_raw(0),
            stride,
            element,
            use_count: 0,
            admitted_as_mixed_cowalk: false,
            admitted_as_paired_cowalk: false,
            admitted_as_streaming_store: false,
            source_has_nested_base,
            write_count: 0,
            fill_write_count: 0,
        });
        candidate.source_has_nested_base |= source_has_nested_base;
        candidate.use_count += 1;
        if is_write {
            candidate.write_count += 1;
        }
        if is_fill_write {
            candidate.fill_write_count += 1;
        }
    }
    if let Place::Index { base, index, .. } = place {
        collect_place_candidates(
            function,
            base,
            induction,
            def_counts,
            affine_defs,
            false,
            false,
            out,
        );
        collect_operand_candidates(function, index, induction, def_counts, affine_defs, out);
    }
}

fn candidate_target(
    function: &MirFunction,
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) -> Option<(Place, usize, ScalarType, i32)> {
    if let Some(target) =
        nested_prefixed_candidate_target(function, place, induction, def_counts, affine_defs)
    {
        return Some(target);
    }

    let Place::Index {
        base,
        index,
        stride,
        element,
    } = place
    else {
        return None;
    };
    let affine = affine_operand(index, induction, affine_defs)?;
    if !base_is_loop_invariant(function, base, induction, def_counts) {
        return None;
    }
    let scaled_stride = stride.checked_mul(affine.scale)?;
    let target_base = prefixed_base_place(base, affine.prefix.clone(), *stride, *element);
    let target = Place::Index {
        base: Box::new(target_base),
        index: copy_local(affine.base),
        stride: scaled_stride,
        element: *element,
    };
    Some((target, scaled_stride, *element, affine.offset))
}

fn nested_prefixed_candidate_target(
    function: &MirFunction,
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) -> Option<(Place, usize, ScalarType, i32)> {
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
    if row_element != element
        || !base_is_loop_invariant(function, root_base, induction, def_counts)
        || !operand_is_loop_invariant(suffix, induction, def_counts)
    {
        return None;
    }
    let affine = affine_operand(index, induction, affine_defs)?;
    if affine.offset != 0 {
        return None;
    }
    let scaled_stride = row_stride.checked_mul(affine.scale)?;
    // Turn A[i][j] with loop-varying i and invariant j into the equivalent
    // cursor base A[j][i * row_stride]. This lets the latch advance one pointer
    // by the row stride instead of rebuilding the nested address each trip.
    let row_base = prefixed_base_place(root_base, affine.prefix.clone(), *row_stride, *element);
    let target_base = Place::Index {
        base: Box::new(row_base),
        index: suffix.clone(),
        stride: *suffix_stride,
        element: *element,
    };
    let target = Place::Index {
        base: Box::new(target_base),
        index: copy_local(affine.base),
        stride: scaled_stride,
        element: *element,
    };
    Some((target, scaled_stride, *element, 0))
}

fn profitable_single_use_nested_candidate(candidate: &Candidate) -> bool {
    candidate.use_count == 1
        && candidate.stride > 1
        && !crate::mir::core::expr::place_contains_deref(&candidate.target)
}

pub(super) fn candidate_is_single_use_cowalk(candidate: &Candidate) -> bool {
    candidate.use_count == 1 && candidate_is_stride_one_nonderef(candidate)
}

fn candidate_is_repeated_use_cowalk(candidate: &Candidate, min_use_count: usize) -> bool {
    // Candidate construction has already proved the indexed base invariant.
    // Repeated-use candidates are retained independently, including inlined
    // array parameters represented as Deref(pointer), so they may anchor the
    // mixed cohort without weakening legality.
    candidate.use_count >= min_use_count && candidate.stride == 1
}

fn candidate_is_single_use_nested_cowalk(candidate: &Candidate) -> bool {
    // Keep the relaxation specific to nested row/column addressing. A flat
    // A[i] access has less address work to remove and does not justify another
    // loop-carried register under the mixed-use rule. Nested Deref bases are
    // allowed here because candidate construction already proved them loop
    // invariant; this is the MIR shape of inlined array parameters.
    candidate.use_count == 1 && candidate.stride == 1 && candidate_has_nested_source_base(candidate)
}

fn candidate_has_nested_source_base(candidate: &Candidate) -> bool {
    candidate.source_has_nested_base
}

fn place_has_nested_index_base(place: &Place) -> bool {
    matches!(
        place,
        Place::Index { base, .. } if matches!(base.as_ref(), Place::Index { .. })
    )
}

fn candidate_is_stride_one_nonderef(candidate: &Candidate) -> bool {
    candidate.stride == 1 && !crate::mir::core::expr::place_contains_deref(&candidate.target)
}

fn profitable_single_use_store_candidate(candidate: &Candidate) -> bool {
    // Single fill stores still pay off under nested reentry: the pointer is
    // reset in the preheader and the invariant RHS avoids extra address reads.
    candidate.use_count == 1
        && candidate.write_count == 1
        && candidate.fill_write_count == 1
        && candidate.stride == 1
}

fn profitable_single_use_streaming_store(candidate: &Candidate) -> bool {
    candidate.use_count == 1
        && candidate.write_count == 1
        && candidate.fill_write_count == 0
        && candidate.stride == 1
}

fn rvalue_is_loop_invariant(
    rvalue: &Rvalue,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_loop_invariant(operand, induction, def_counts),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_is_loop_invariant(arg, induction, def_counts)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_loop_invariant(lhs, induction, def_counts)
                && operand_is_loop_invariant(rhs, induction, def_counts)
        }
        Rvalue::AddressOf(place) => place_is_loop_invariant(place, induction, def_counts),
        Rvalue::Load(_) => false,
    }
}

fn operand_is_loop_invariant(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => {
            place_is_loop_invariant(place, induction, def_counts)
        }
    }
}

fn place_is_loop_invariant(
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match place {
        Place::Local(local) => *local != induction && !def_counts.contains_key(local),
        Place::Global(_) => true,
        Place::Deref(_) | Place::Index { .. } => false,
    }
}
