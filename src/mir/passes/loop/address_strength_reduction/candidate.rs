use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::range::{IntRangeFact, RangeFacts, RangeState};
use crate::mir::analysis::reaching_definition::{
    DefLocation, DefSite, ProgramPoint, ReachingDefinitionAnalysis, ReachingOrigin,
};
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{DominatorTree, NaturalLoop};
use crate::mir::core::expr::copy_local;
use crate::mir::core::visit::{visit_statement_places, PlaceContext};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement,
};

use super::affine_index::{
    affine_operand, base_is_loop_invariant, prefixed_base_place, AffineDefinition, AffineIndex,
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
    pub admission: CursorAdmission,
    // A direct `local = &target` result can carry a single-use grouped stream
    // without a second pointer local once LoopValueContract proves it closed.
    pub address_result: Option<LocalId>,
    // PERF: Affine-prefix canonicalization can synthesize a nested target for
    // a flat source access. Preserve source shape so that synthetic nesting
    // cannot qualify as the stronger mixed co-walk profitability anchor.
    source_has_nested_base: bool,
    write_count: usize,
    fill_write_count: usize,
}

/// Canonical address recurrence for one affine MIR place.
///
/// `cursor_stride` advances the retained pointer between iterations, while
/// `residual_stride` scales a constant offset left in the original access.
/// They differ for `base[scale * iv + offset]`.
pub(super) struct AffineAddressStream {
    pub target: Place,
    pub cursor_stride: usize,
    pub residual_offset: i32,
    pub residual_stride: usize,
    pub element: ScalarType,
    pub nested_prefixed: bool,
    affine_scale: usize,
    affine_prefix: Option<Operand>,
    affine_definition: Option<AffineDefinition>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RuntimeStrideStream {
    pub target: Place,
    pub base: Place,
    pub stride: usize,
    pub element: ScalarType,
    pub scale: Operand,
    pub prefix: Option<Operand>,
}

struct RuntimeIndex {
    scale: Operand,
    prefix: Option<Operand>,
}

#[derive(Clone, Copy)]
struct RuntimeBoundary {
    block: BasicBlockId,
    statement: usize,
}

/// The unique profitability proof that admits an address cursor.
///
/// Legality is common to every variant. Optional variants additionally need
/// their cohort-specific pressure or control-flow gate before rewriting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CursorAdmission {
    Independent,
    MixedCowalk,
    GroupedCowalk,
    StreamingStore,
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
    reaching: &ReachingDefinitionAnalysis,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    address_taken: &HashSet<LocalId>,
) -> BTreeSet<Place> {
    let mut invalid = BTreeSet::new();
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for (statement_index, statement) in block.statements.iter().enumerate() {
            if reaching_unique_loop_definition(
                function,
                reaching,
                natural_loop,
                induction,
                *block_id,
                statement_index,
            ) {
                let mut statement_candidates = BTreeMap::new();
                collect_statement_candidates(
                    statement,
                    induction,
                    def_counts,
                    affine_defs,
                    address_taken,
                    &mut statement_candidates,
                );
                invalid.extend(statement_candidates.into_keys());
            } else {
                invalid.extend(unavailable_affine_candidate_keys(
                    function,
                    statement,
                    *block_id,
                    statement_index,
                    reaching,
                    induction,
                    def_counts,
                    affine_defs,
                    address_taken,
                ));
            }
        }
    }
    invalid
}

fn reaching_unique_loop_definition(
    function: &MirFunction,
    reaching: &ReachingDefinitionAnalysis,
    natural_loop: &NaturalLoop,
    local: LocalId,
    block: BasicBlockId,
    statement: usize,
) -> bool {
    let point = ProgramPoint::before_statement(block, statement);
    let ReachingOrigin::Unique(definition) = reaching.origin_at(function, local, point) else {
        return false;
    };
    let DefLocation::Statement {
        block: def_block, ..
    } = definition.location
    else {
        return false;
    };
    natural_loop.blocks.contains(&def_block)
}

#[allow(clippy::too_many_arguments)]
fn unavailable_affine_candidate_keys(
    function: &MirFunction,
    statement: &Statement,
    block: BasicBlockId,
    statement_index: usize,
    reaching: &ReachingDefinitionAnalysis,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    address_taken: &HashSet<LocalId>,
) -> BTreeSet<Place> {
    let mut invalid = BTreeSet::new();
    visit_statement_places(statement, &mut |place, _| {
        let Some(stream) =
            candidate_address_stream(place, induction, def_counts, affine_defs, address_taken)
        else {
            return;
        };
        if !affine_definition_available_at(
            function,
            stream.affine_definition,
            block,
            statement_index,
            reaching,
        ) {
            invalid.insert(stream.target);
        }
    });
    invalid
}

fn affine_definition_available_at(
    function: &MirFunction,
    definition: Option<AffineDefinition>,
    use_block: BasicBlockId,
    use_statement: usize,
    reaching: &ReachingDefinitionAnalysis,
) -> bool {
    let Some(definition) = definition else {
        return true;
    };
    reaching.definition_reaches(
        function,
        DefSite {
            local: definition.local,
            location: DefLocation::Statement {
                block: definition.block,
                statement: definition.statement,
            },
        },
        ProgramPoint::before_statement(use_block, use_statement),
    )
}

pub(super) fn collect_candidates(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    address_taken: &HashSet<LocalId>,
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
                &statement,
                induction,
                def_counts,
                affine_defs,
                address_taken,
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
    // PERF: After invariant row bases are available, each nested stride-one
    // stream costs an RV64GC scale-plus-add per iteration and one cursor add
    // removes that pair. Admit a pair or a complete four-lane cohort; the
    // caller's pressure gate bounds the added live pointers. Three unrelated
    // streams retain the conservative policy established by BOOM ablation.
    // Count only legality-surviving keys so an invalid partner cannot admit a
    // remaining singleton.
    let allow_single_use_grouped_cowalk =
        min_use_count > 1 && matches!(single_use_nested_cowalk_count, 2 | 4) && by_key.len() <= 4;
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
            if invalid_keys.contains(&key) {
                return None;
            }
            let profitable_single_use =
                min_use_count > 1 && profitable_single_use_nested_candidate(&candidate);
            let profitable_cowalk_single_use =
                allow_single_use_cowalk && candidate_is_single_use_cowalk(&candidate);
            let profitable_mixed_cowalk_single_use =
                allow_single_use_mixed_cowalk && candidate_is_single_use_nested_cowalk(&candidate);
            let profitable_grouped_cowalk_single_use = allow_single_use_grouped_cowalk
                && candidate_is_single_use_nested_cowalk(&candidate);
            let profitable_store_single_use =
                min_use_count > 1 && profitable_single_use_store_candidate(&candidate);
            let profitable_streaming_store_single_use = allow_single_use_streaming_store
                && profitable_single_use_streaming_store(&candidate);
            let independently_profitable = (candidate.use_count >= min_use_count
                && (allow_single_use_candidates || candidate.use_count >= 2))
                || profitable_single_use
                || profitable_cowalk_single_use
                || profitable_store_single_use;
            candidate.admission = if independently_profitable {
                CursorAdmission::Independent
            } else if profitable_mixed_cowalk_single_use {
                CursorAdmission::MixedCowalk
            } else if profitable_grouped_cowalk_single_use {
                CursorAdmission::GroupedCowalk
            } else if profitable_streaming_store_single_use {
                CursorAdmission::StreamingStore
            } else {
                return None;
            };
            Some(candidate)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn candidate_index_arithmetic_is_no_wrap(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    preheader: BasicBlockId,
    dom: &DominatorTree,
    range: &RangeFacts,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    address_taken: &HashSet<LocalId>,
    candidate: &Candidate,
) -> bool {
    let Some(latch) = natural_loop.unique_latch() else {
        return false;
    };
    let Some(mut seed_state) = range.in_state(preheader).cloned() else {
        return false;
    };
    let Some(preheader_block) = function.blocks.get(preheader) else {
        return false;
    };
    for statement in &preheader_block.statements {
        seed_state.transfer_statement(statement);
    }
    let mut found = false;
    let mut valid = true;
    let mut seed_proved = false;
    let mut must_execute_before_update = false;
    for block_id in &natural_loop.blocks {
        let (Some(block), Some(mut state)) = (
            function.blocks.get(*block_id),
            range.in_state(*block_id).cloned(),
        ) else {
            return false;
        };
        for statement in &block.statements {
            visit_statement_places(statement, &mut |place, _| {
                let Some(stream) = candidate_address_stream(
                    place,
                    induction,
                    def_counts,
                    affine_defs,
                    address_taken,
                ) else {
                    return;
                };
                if stream.target == candidate.target {
                    found = true;
                    valid &= constant_affine_index_is_no_wrap(&stream, induction, &state);
                    seed_proved |=
                        constant_affine_cursor_seed_is_no_wrap(&stream, induction, &seed_state);
                    // If this use dominates the latch, every cursor-carrying
                    // iteration observes the original expression before the
                    // induction update. Its proved in-range value therefore
                    // also proves the seed-to-first-use segment; exit-only
                    // seeds are unobservable and a reentry resets the cursor.
                    must_execute_before_update |= dom.dominates(*block_id, latch);
                }
            });
            state.transfer_statement(statement);
        }
    }
    found && valid && (seed_proved || must_execute_before_update)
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
    address_taken: &HashSet<LocalId>,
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
                statement,
                induction,
                def_counts,
                affine_defs,
                address_taken,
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
    statement: &Statement,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    address_taken: &HashSet<LocalId>,
    out: &mut BTreeMap<Place, Candidate>,
) {
    let address_result = match statement {
        Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::AddressOf(address),
        } => Some((*destination, address)),
        _ => None,
    };
    let fill_write = match statement {
        Statement::Assign { rvalue, .. } => {
            rvalue_is_loop_invariant(rvalue, induction, def_counts, address_taken)
        }
        Statement::ZeroInit { .. } => true,
        Statement::Store { .. } => false,
    };
    visit_statement_places(statement, &mut |place, context| {
        let Some(stream) =
            candidate_address_stream(place, induction, def_counts, affine_defs, address_taken)
        else {
            return;
        };
        let source_has_nested_base = place_has_nested_index_base(place);
        let candidate = out.entry(stream.target.clone()).or_insert(Candidate {
            target: stream.target,
            ptr: LocalId::from_raw(0),
            stride: stream.cursor_stride,
            element: stream.element,
            use_count: 0,
            admission: CursorAdmission::Independent,
            address_result: None,
            source_has_nested_base,
            write_count: 0,
            fill_write_count: 0,
        });
        candidate.source_has_nested_base |= source_has_nested_base;
        candidate.use_count += 1;
        if address_result.is_some_and(|(_, address)| address == place) {
            candidate.address_result = address_result.map(|(destination, _)| destination);
        }
        if context == PlaceContext::WriteTarget {
            candidate.write_count += 1;
            if fill_write {
                candidate.fill_write_count += 1;
            }
        }
    });
}

fn candidate_address_stream(
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    address_taken: &HashSet<LocalId>,
) -> Option<AffineAddressStream> {
    normalize_address_stream(
        place,
        induction,
        def_counts,
        affine_defs,
        address_taken,
        true,
    )
}

pub(super) fn normalized_address_stream(
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    address_taken: &HashSet<LocalId>,
) -> Option<AffineAddressStream> {
    if !place_avoids_address_unstable_values(place, address_taken) {
        return None;
    }
    normalize_address_stream(
        place,
        induction,
        def_counts,
        affine_defs,
        address_taken,
        false,
    )
}

fn place_avoids_address_unstable_values(place: &Place, address_taken: &HashSet<LocalId>) -> bool {
    match place {
        Place::Local(local) | Place::Deref(local) => !address_taken.contains(local),
        Place::Global(_) => true,
        Place::Index { base, index, .. } => {
            place_avoids_address_unstable_values(base, address_taken)
                && operand_avoids_address_unstable_values(index, address_taken)
        }
    }
}

fn operand_avoids_address_unstable_values(
    operand: &Operand,
    address_taken: &HashSet<LocalId>,
) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => place_avoids_address_unstable_values(place, address_taken),
        Operand::Move(_) => false,
    }
}

fn normalize_address_stream(
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    address_taken: &HashSet<LocalId>,
    require_invariant_inputs: bool,
) -> Option<AffineAddressStream> {
    if let Some(target) = nested_prefixed_address_stream(
        place,
        induction,
        def_counts,
        affine_defs,
        address_taken,
        require_invariant_inputs,
    ) {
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
    if affine
        .prefix
        .as_ref()
        .is_some_and(|prefix| !operand_avoids_address_unstable_values(prefix, address_taken))
    {
        return None;
    }
    if require_invariant_inputs
        && !base_is_loop_invariant(base, induction, def_counts, address_taken)
    {
        return None;
    }
    let scaled_stride = stride.checked_mul(affine.scale)?;
    let target_base = prefixed_base_place(base, affine.prefix.clone(), *stride, *element);
    let target = Place::Index {
        base: Box::new(target_base),
        index: copy_local(induction),
        stride: scaled_stride,
        element: *element,
    };
    Some(AffineAddressStream {
        target,
        cursor_stride: scaled_stride,
        residual_offset: affine.offset,
        residual_stride: *stride,
        element: *element,
        nested_prefixed: false,
        affine_scale: affine.scale,
        affine_prefix: affine.prefix,
        affine_definition: affine.definition,
    })
}

fn nested_prefixed_address_stream(
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    address_taken: &HashSet<LocalId>,
    require_invariant_inputs: bool,
) -> Option<AffineAddressStream> {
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
    if require_invariant_inputs
        && (!base_is_loop_invariant(root_base, induction, def_counts, address_taken)
            || !operand_is_loop_invariant(suffix, induction, def_counts, address_taken))
    {
        return None;
    }
    let affine = affine_operand(index, induction, affine_defs)?;
    if affine
        .prefix
        .as_ref()
        .is_some_and(|prefix| !operand_avoids_address_unstable_values(prefix, address_taken))
    {
        return None;
    }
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
        index: copy_local(induction),
        stride: scaled_stride,
        element: *element,
    };
    Some(AffineAddressStream {
        target,
        cursor_stride: scaled_stride,
        residual_offset: 0,
        residual_stride: *suffix_stride,
        element: *element,
        nested_prefixed: true,
        affine_scale: affine.scale,
        affine_prefix: affine.prefix,
        affine_definition: affine.definition,
    })
}

fn constant_affine_index_is_no_wrap(
    stream: &AffineAddressStream,
    induction: LocalId,
    state: &RangeState,
) -> bool {
    let induction = fact_bounds(state.local_fact(induction));
    let prefix = stream
        .affine_prefix
        .as_ref()
        .map_or((0, 0), |operand| fact_bounds(state.operand_fact(operand)));
    let Ok(scale) = i128::try_from(stream.affine_scale) else {
        return false;
    };
    let scaled = (induction.0 * scale, induction.1 * scale);
    let base = (scaled.0 + prefix.0, scaled.1 + prefix.1);
    let offset = i128::from(stream.residual_offset);
    interval_is_i32(scaled)
        && interval_is_i32(base)
        && interval_is_i32((base.0 + offset, base.1 + offset))
}

fn constant_affine_cursor_seed_is_no_wrap(
    stream: &AffineAddressStream,
    induction: LocalId,
    state: &RangeState,
) -> bool {
    let induction = fact_bounds(state.local_fact(induction));
    let prefix = stream
        .affine_prefix
        .as_ref()
        .map_or((0, 0), |operand| fact_bounds(state.operand_fact(operand)));
    let Ok(scale) = i128::try_from(stream.affine_scale) else {
        return false;
    };
    let scaled = (induction.0 * scale, induction.1 * scale);
    interval_is_i32(scaled) && interval_is_i32((scaled.0 + prefix.0, scaled.1 + prefix.1))
}

fn fact_bounds(fact: IntRangeFact) -> (i128, i128) {
    match fact {
        IntRangeFact::Range { min, max } => (i128::from(min), i128::from(max)),
        IntRangeFact::Unknown => (i128::from(i32::MIN), i128::from(i32::MAX)),
    }
}

fn interval_is_i32((min, max): (i128, i128)) -> bool {
    i128::from(i32::MIN) <= min && max <= i128::from(i32::MAX)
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
    address_taken: &HashSet<LocalId>,
) -> bool {
    match rvalue {
        Rvalue::Use(operand) => {
            operand_is_loop_invariant(operand, induction, def_counts, address_taken)
        }
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_is_loop_invariant(arg, induction, def_counts, address_taken)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_loop_invariant(lhs, induction, def_counts, address_taken)
                && operand_is_loop_invariant(rhs, induction, def_counts, address_taken)
        }
        Rvalue::AddressOf(place) => {
            place_is_loop_invariant(place, induction, def_counts, address_taken)
        }
        Rvalue::Load(_) => false,
    }
}

fn operand_is_loop_invariant(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => {
            place_is_loop_invariant(place, induction, def_counts, address_taken)
        }
        Operand::Move(_) => false,
    }
}

fn place_is_loop_invariant(
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
) -> bool {
    match place {
        Place::Local(local) => {
            *local != induction && !def_counts.contains_key(local) && !address_taken.contains(local)
        }
        // This predicate classifies a copied value, not the identity of a
        // base address. A global copy is a memory read and has no stable value
        // without a RegionMemoryEffects/MemorySSA proof.
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
    }
}

pub(super) fn runtime_stride_streams(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    preheader: BasicBlockId,
    dom: &DominatorTree,
    range: &RangeFacts,
    reaching: &ReachingDefinitionAnalysis,
    induction: LocalId,
    induction_step: i32,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
) -> Result<Vec<RuntimeStrideStream>, CompileError> {
    if induction_step != 1 {
        return Ok(Vec::new());
    }
    let Some(mut seed_state) = range.in_state(preheader).cloned() else {
        return Ok(Vec::new());
    };
    let Some(preheader_block) = function.blocks.get(preheader) else {
        return Ok(Vec::new());
    };
    for statement in &preheader_block.statements {
        seed_state.transfer_statement(statement);
    }
    let Some(latch) = natural_loop.unique_latch() else {
        return Ok(Vec::new());
    };
    let mut streams = BTreeMap::<Place, RuntimeStrideStream>::new();
    let mut invalid = BTreeSet::new();
    let mut seed_proved = BTreeSet::new();
    let mut must_execute_before_update = BTreeSet::new();
    for block_id in &natural_loop.blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid runtime-stride block"))?;
        let Some(mut state) = range.in_state(*block_id).cloned() else {
            return Ok(Vec::new());
        };
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let boundary = RuntimeBoundary {
                block: *block_id,
                statement: statement_index,
            };
            visit_statement_places(statement, &mut |place, _| {
                let stream = runtime_stride_stream(
                    place,
                    function,
                    boundary,
                    reaching,
                    induction,
                    def_counts,
                    address_taken,
                );
                match stream {
                    Some(stream)
                        if !reaching_unique_loop_definition(
                            function,
                            reaching,
                            natural_loop,
                            induction,
                            boundary.block,
                            boundary.statement,
                        ) && runtime_index_is_no_wrap(&stream, induction, &state) =>
                    {
                        let target = stream.target.clone();
                        if runtime_cursor_seed_is_no_wrap(&stream, induction, &seed_state) {
                            seed_proved.insert(target.clone());
                        }
                        if dom.dominates(*block_id, latch) {
                            must_execute_before_update.insert(target.clone());
                        }
                        match streams.get(&target) {
                            Some(previous) if previous != &stream => {
                                invalid.insert(target);
                            }
                            Some(_) => {}
                            None => {
                                streams.insert(target, stream);
                            }
                        }
                    }
                    Some(stream) => {
                        invalid.insert(stream.target);
                    }
                    None if matches!(place, Place::Index { .. }) => {
                        // Rewriting is keyed by exact Place. If any identical
                        // occurrence lacks a reaching-definition/no-wrap proof,
                        // a later proved occurrence must not rewrite it globally.
                        invalid.insert(place.clone());
                    }
                    None => {}
                }
            });
            state.transfer_statement(statement);
        }
    }
    streams.retain(|target, _| {
        !invalid.contains(target)
            && (seed_proved.contains(target) || must_execute_before_update.contains(target))
    });
    Ok(streams.into_values().take(2).collect())
}

fn runtime_stride_stream(
    place: &Place,
    function: &MirFunction,
    boundary: RuntimeBoundary,
    reaching: &ReachingDefinitionAnalysis,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
) -> Option<RuntimeStrideStream> {
    let Place::Index {
        base,
        index,
        stride,
        element,
    } = place
    else {
        return None;
    };
    if !base_is_loop_invariant(base, induction, def_counts, address_taken) {
        return None;
    }
    let index = runtime_index(
        index,
        induction,
        def_counts,
        address_taken,
        function,
        reaching,
        boundary,
        &mut HashSet::new(),
    )?;
    Some(RuntimeStrideStream {
        target: place.clone(),
        base: *base.clone(),
        stride: *stride,
        element: *element,
        scale: index.scale,
        prefix: index.prefix,
    })
}

fn reaching_local_rvalue_at_point<'a>(
    function: &'a MirFunction,
    reaching: &'a ReachingDefinitionAnalysis,
    local: LocalId,
    boundary: RuntimeBoundary,
) -> Option<(DefSite, &'a Rvalue)> {
    let point = ProgramPoint::before_statement(boundary.block, boundary.statement);
    let ReachingOrigin::Unique(definition) = reaching.origin_at(function, local, point) else {
        return None;
    };
    Some((definition, reaching.definition_rvalue(function, definition)?))
}

fn runtime_index(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
    function: &MirFunction,
    reaching: &ReachingDefinitionAnalysis,
    boundary: RuntimeBoundary,
    visiting: &mut HashSet<LocalId>,
) -> Option<RuntimeIndex> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    if address_taken.contains(local) {
        return None;
    }
    if !visiting.insert(*local) {
        return None;
    }
    let result = reaching_local_rvalue_at_point(function, reaching, *local, boundary).and_then(
        |(definition, rvalue)| {
            let DefLocation::Statement {
                block: definition_block,
                statement: definition_statement,
            } = definition.location
            else {
                return None;
            };
            let definition_boundary = RuntimeBoundary {
                block: definition_block,
                statement: definition_statement,
            };
            match rvalue {
                Rvalue::Use(source) => runtime_index(
                    source,
                    induction,
                    def_counts,
                    address_taken,
                    function,
                    reaching,
                    definition_boundary,
                    visiting,
                ),
                Rvalue::Binary {
                    op: MirBinaryOp::Mul,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                } => runtime_product_at(
                    lhs,
                    rhs,
                    induction,
                    def_counts,
                    address_taken,
                    function,
                    reaching,
                    definition_boundary,
                ),
                Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                } => runtime_sum(
                    lhs,
                    rhs,
                    induction,
                    def_counts,
                    address_taken,
                    function,
                    reaching,
                    definition_boundary,
                    visiting,
                ),
                Rvalue::Binary { .. }
                | Rvalue::Unary { .. }
                | Rvalue::Cast { .. }
                | Rvalue::AddressOf(_)
                | Rvalue::Load(_) => None,
            }
        },
    );
    visiting.remove(local);
    result
}

fn runtime_product_at(
    lhs: &Operand,
    rhs: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
    function: &MirFunction,
    reaching: &ReachingDefinitionAnalysis,
    boundary: RuntimeBoundary,
) -> Option<RuntimeIndex> {
    let scale = if runtime_operand_is_induction_at(
        lhs,
        induction,
        function,
        reaching,
        boundary,
    ) && runtime_operand_is_invariant(rhs, induction, def_counts, address_taken)
    {
        rhs
    } else if runtime_operand_is_induction_at(
        rhs,
        induction,
        function,
        reaching,
        boundary,
    )
        && runtime_operand_is_invariant(lhs, induction, def_counts, address_taken)
    {
        lhs
    } else {
        return None;
    };
    Some(RuntimeIndex {
        scale: scale.clone(),
        prefix: None,
    })
}

fn runtime_operand_is_induction_at(
    operand: &Operand,
    induction: LocalId,
    function: &MirFunction,
    reaching: &ReachingDefinitionAnalysis,
    boundary: RuntimeBoundary,
) -> bool {
    let Operand::Copy(place) = operand else {
        return false;
    };
    let Place::Local(local) = place.as_ref() else {
        return false;
    };
    if *local == induction {
        return true;
    }
    let Some((definition, rvalue)) =
        reaching_local_rvalue_at_point(function, reaching, *local, boundary)
    else {
        return false;
    };
    let DefLocation::Statement { block, statement } = definition.location else {
        return false;
    };
    matches!(rvalue, Rvalue::Use(source) if runtime_operand_is_induction_at(
        source,
        induction,
        function,
        reaching,
        RuntimeBoundary { block, statement },
    ))
}

fn runtime_sum(
    lhs: &Operand,
    rhs: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
    function: &MirFunction,
    reaching: &ReachingDefinitionAnalysis,
    boundary: RuntimeBoundary,
    visiting: &mut HashSet<LocalId>,
) -> Option<RuntimeIndex> {
    let lhs_index = runtime_index(
        lhs,
        induction,
        def_counts,
        address_taken,
        function,
        reaching,
        boundary,
        visiting,
    );
    let rhs_index = runtime_index(
        rhs,
        induction,
        def_counts,
        address_taken,
        function,
        reaching,
        boundary,
        visiting,
    );
    match (lhs_index, rhs_index) {
        (Some(mut index), None)
            if runtime_operand_is_invariant(rhs, induction, def_counts, address_taken) =>
        {
            index.prefix = Some(rhs.clone());
            Some(index)
        }
        (None, Some(mut index))
            if runtime_operand_is_invariant(lhs, induction, def_counts, address_taken) =>
        {
            index.prefix = Some(lhs.clone());
            Some(index)
        }
        _ => None,
    }
}

fn runtime_index_is_no_wrap(
    stream: &RuntimeStrideStream,
    induction: LocalId,
    state: &RangeState,
) -> bool {
    runtime_affine_is_no_wrap(stream, induction, state)
}

fn runtime_cursor_seed_is_no_wrap(
    stream: &RuntimeStrideStream,
    induction: LocalId,
    state: &RangeState,
) -> bool {
    runtime_affine_is_no_wrap(stream, induction, state)
}

fn runtime_affine_is_no_wrap(
    stream: &RuntimeStrideStream,
    induction: LocalId,
    state: &RangeState,
) -> bool {
    let product = interval_product(
        fact_bounds(state.local_fact(induction)),
        fact_bounds(state.operand_fact(&stream.scale)),
    );
    if !interval_is_i32(product) {
        return false;
    }
    let prefix = stream
        .prefix
        .as_ref()
        .map_or((0, 0), |operand| fact_bounds(state.operand_fact(operand)));
    interval_is_i32((product.0 + prefix.0, product.1 + prefix.1))
}

fn interval_product(lhs: (i128, i128), rhs: (i128, i128)) -> (i128, i128) {
    let products = [lhs.0 * rhs.0, lhs.0 * rhs.1, lhs.1 * rhs.0, lhs.1 * rhs.1];
    let mut min = products[0];
    let mut max = products[0];
    for value in products.into_iter().skip(1) {
        min = min.min(value);
        max = max.max(value);
    }
    (min, max)
}

fn runtime_operand_is_invariant(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(_)) => true,
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => {
                *local != induction
                    && !def_counts.contains_key(local)
                    && !address_taken.contains(local)
            }
            // Global address identity is stable, but its loaded scalar value
            // may change between iterations and cannot seed a cursor.
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
        },
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => false,
    }
}
