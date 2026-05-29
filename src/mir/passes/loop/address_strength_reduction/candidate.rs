use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::hir::ScalarType;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::core::expr::copy_local;
use crate::mir::{
    LocalDecl, LocalId, LocalKind, MirFunction, MirType, Operand, Place, Rvalue, Statement,
};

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
}

pub(super) fn loop_inductions(scev: &ScevAnalysis, natural_loop: &NaturalLoop) -> Vec<Induction> {
    scev.loop_add_recs(natural_loop.header, natural_loop.latch)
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
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    invalid_keys: &BTreeSet<Place>,
    min_use_count: usize,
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
    let mut candidates = by_key
        .into_iter()
        .filter(|(key, candidate)| {
            let profitable_single_use =
                min_use_count > 1 && profitable_single_use_nested_candidate(candidate);
            let profitable_cowalk_single_use =
                allow_single_use_cowalk && candidate_is_single_use_cowalk(candidate);
            !invalid_keys.contains(key)
                && (candidate.use_count >= min_use_count
                    || profitable_single_use
                    || profitable_cowalk_single_use)
                && (allow_single_use_candidates
                    || candidate.use_count >= 2
                    || profitable_single_use
                    || profitable_cowalk_single_use)
        })
        .map(|(_, candidate)| candidate)
        .collect::<Vec<_>>();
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
    candidates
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
            collect_place_candidates(function, place, induction, def_counts, affine_defs, out);
            collect_rvalue_candidates(function, rvalue, induction, def_counts, affine_defs, out);
        }
        Statement::Store { address, value, .. } => {
            collect_operand_candidates(function, address, induction, def_counts, affine_defs, out);
            collect_operand_candidates(function, value, induction, def_counts, affine_defs, out);
        }
        Statement::ZeroInit { place, .. } => {
            collect_place_candidates(function, place, induction, def_counts, affine_defs, out);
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
            collect_place_candidates(function, place, induction, def_counts, affine_defs, out);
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
        collect_place_candidates(function, place, induction, def_counts, affine_defs, out);
    }
}

fn collect_place_candidates(
    function: &MirFunction,
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    out: &mut BTreeMap<Place, Candidate>,
) {
    if let Some((target, stride, element, _)) =
        candidate_target(function, place, induction, def_counts, affine_defs)
    {
        let candidate = out.entry(target.clone()).or_insert(Candidate {
            target,
            ptr: LocalId::from_raw(0),
            stride,
            element,
            use_count: 0,
        });
        candidate.use_count += 1;
    }
    if let Place::Index { base, index, .. } = place {
        collect_place_candidates(function, base, induction, def_counts, affine_defs, out);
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

fn profitable_single_use_nested_candidate(candidate: &Candidate) -> bool {
    candidate.use_count == 1
        && candidate.stride > 1
        && !crate::mir::core::expr::place_contains_deref(&candidate.target)
}

pub(super) fn candidate_is_single_use_cowalk(candidate: &Candidate) -> bool {
    candidate.use_count == 1
        && candidate.stride == 1
        && !crate::mir::core::expr::place_contains_deref(&candidate.target)
}
