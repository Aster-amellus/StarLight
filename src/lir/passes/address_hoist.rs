use std::collections::BTreeMap;

use super::copy_propagation::copy_vreg;
use super::*;

#[derive(Debug, Clone)]
struct IndexBaseCandidate {
    place: LirPlace,
    first_statement: usize,
    last_statement: usize,
    count: usize,
    deps: Vec<VRegId>,
}

pub(super) fn hoist_repeated_index_bases(function: &mut LirFunction) -> bool {
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        let candidates = repeated_block_index_bases(&block.statements);
        if candidates.is_empty() {
            continue;
        }

        let mut rewritten = Vec::with_capacity(block.statements.len());
        let mut hoisted = BTreeMap::<LirPlace, VRegId>::new();
        for (index, mut statement) in block.statements.drain(..).enumerate() {
            let mut replacements = BTreeMap::<LirPlace, VRegId>::new();
            for (key, place) in candidates
                .iter()
                .filter(|(_, candidate)| candidate.first_statement == index)
                .map(|(key, candidate)| (key.clone(), candidate.place.clone()))
            {
                let Some(element) = index_place_element(&place) else {
                    continue;
                };
                let addr = function.vregs.push(crate::lir::VRegDecl {
                    name: Some("row.addr".to_string()),
                    ty: crate::mir::MirType::Pointer { pointee: element },
                    kind: crate::mir::LocalKind::Temp,
                    source: None,
                });
                replacements.insert(key.clone(), addr);
                hoisted.insert(key, addr);
                rewritten.push(LirStatement::Assign {
                    place: LirPlace::VReg(addr),
                    rvalue: LirRvalue::AddressOf(place),
                });
            }

            if !replacements.is_empty() {
                changed = true;
            }
            for (key, _) in candidates.iter().filter(|(_, candidate)| {
                candidate.first_statement < index && index <= candidate.last_statement
            }) {
                if let Some(addr) = hoisted.get(key).copied() {
                    replacements.entry(key.clone()).or_insert(addr);
                }
            }
            if !replacements.is_empty() {
                rewrite_statement_index_bases(&mut statement, &replacements);
            }
            rewritten.push(statement);
        }
        block.statements = rewritten;
    }
    changed
}

fn repeated_block_index_bases(
    statements: &[LirStatement],
) -> BTreeMap<LirPlace, IndexBaseCandidate> {
    let mut candidates = BTreeMap::<LirPlace, IndexBaseCandidate>::new();
    for (index, statement) in statements.iter().enumerate() {
        collect_statement_index_base_candidates(statement, index, &mut candidates);
    }

    candidates.retain(|_, candidate| {
        candidate.count > 1
            && !candidate_has_move_operand(candidate)
            && !candidate_dependency_redefined(statements, candidate)
    });
    candidates
}

fn collect_statement_index_base_candidates(
    statement: &LirStatement,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            collect_place_index_base_candidates(place, statement_index, candidates);
            collect_rvalue_index_base_candidates(rvalue, statement_index, candidates);
        }
        LirStatement::Store { address, value, .. } => {
            collect_operand_index_base_candidates(address, statement_index, candidates);
            collect_operand_index_base_candidates(value, statement_index, candidates);
        }
        LirStatement::ZeroInit { place, .. } => {
            collect_place_index_base_candidates(place, statement_index, candidates);
        }
    }
}

fn collect_rvalue_index_base_candidates(
    rvalue: &LirRvalue,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    match rvalue {
        LirRvalue::Use(operand) => {
            collect_operand_index_base_candidates(operand, statement_index, candidates);
        }
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            collect_operand_index_base_candidates(arg, statement_index, candidates);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            collect_operand_index_base_candidates(lhs, statement_index, candidates);
            collect_operand_index_base_candidates(rhs, statement_index, candidates);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            collect_place_index_base_candidates(place, statement_index, candidates);
        }
    }
}

fn collect_operand_index_base_candidates(
    operand: &LirOperand,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            collect_place_index_base_candidates(place, statement_index, candidates);
        }
        LirOperand::Const(_) => {}
    }
}

fn collect_place_index_base_candidates(
    place: &LirPlace,
    statement_index: usize,
    candidates: &mut BTreeMap<LirPlace, IndexBaseCandidate>,
) {
    match place {
        LirPlace::Index { base, index, .. } => {
            if matches!(base.as_ref(), LirPlace::Index { .. }) {
                let key = base.as_ref().clone();
                let mut deps = Vec::new();
                collect_place_vregs(base, &mut deps);
                candidates
                    .entry(key)
                    .and_modify(|candidate| {
                        candidate.count += 1;
                        candidate.last_statement = statement_index;
                    })
                    .or_insert(IndexBaseCandidate {
                        place: base.as_ref().clone(),
                        first_statement: statement_index,
                        last_statement: statement_index,
                        count: 1,
                        deps,
                    });
            }
            collect_place_index_base_candidates(base, statement_index, candidates);
            collect_operand_index_base_candidates(index, statement_index, candidates);
        }
        LirPlace::Deref(address) => {
            collect_operand_index_base_candidates(address, statement_index, candidates);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn candidate_has_move_operand(candidate: &IndexBaseCandidate) -> bool {
    place_has_move_operand(&candidate.place)
}

fn place_has_move_operand(place: &LirPlace) -> bool {
    match place {
        LirPlace::Deref(address) => operand_has_move_place(address),
        LirPlace::Index { base, index, .. } => {
            place_has_move_operand(base) || operand_has_move_place(index)
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => false,
    }
}

fn operand_has_move_place(operand: &LirOperand) -> bool {
    match operand {
        LirOperand::Move(_) => true,
        LirOperand::Copy(place) => place_has_move_operand(place),
        LirOperand::Const(_) => false,
    }
}

fn candidate_dependency_redefined(
    statements: &[LirStatement],
    candidate: &IndexBaseCandidate,
) -> bool {
    statements[candidate.first_statement..=candidate.last_statement]
        .iter()
        .any(|statement| statement_defines_any(statement, &candidate.deps))
}

fn statement_defines_any(statement: &LirStatement, deps: &[VRegId]) -> bool {
    match statement {
        LirStatement::Assign {
            place: LirPlace::VReg(vreg),
            ..
        } => deps.contains(vreg),
        LirStatement::Assign { .. }
        | LirStatement::Store { .. }
        | LirStatement::ZeroInit { .. } => false,
    }
}

pub(super) fn rewrite_statement_index_bases(
    statement: &mut LirStatement,
    replacements: &BTreeMap<LirPlace, VRegId>,
) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            rewrite_place_index_bases(place, replacements);
            rewrite_rvalue_index_bases(rvalue, replacements);
        }
        LirStatement::Store { address, value, .. } => {
            rewrite_operand_index_bases(address, replacements);
            rewrite_operand_index_bases(value, replacements);
        }
        LirStatement::ZeroInit { place, .. } => rewrite_place_index_bases(place, replacements),
    }
}

pub(super) fn rewrite_rvalue_index_bases(
    rvalue: &mut LirRvalue,
    replacements: &BTreeMap<LirPlace, VRegId>,
) {
    match rvalue {
        LirRvalue::Use(operand) => rewrite_operand_index_bases(operand, replacements),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            rewrite_operand_index_bases(arg, replacements);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand_index_bases(lhs, replacements);
            rewrite_operand_index_bases(rhs, replacements);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            rewrite_place_index_bases(place, replacements);
        }
    }
}

pub(super) fn rewrite_operand_index_bases(
    operand: &mut LirOperand,
    replacements: &BTreeMap<LirPlace, VRegId>,
) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            rewrite_place_index_bases(place, replacements);
        }
        LirOperand::Const(_) => {}
    }
}

pub(super) fn rewrite_place_index_bases(
    place: &mut LirPlace,
    replacements: &BTreeMap<LirPlace, VRegId>,
) {
    match place {
        LirPlace::Index { base, index, .. } => {
            if let Some(addr) = replacements.get(base.as_ref()).copied() {
                **base = LirPlace::Deref(Box::new(copy_vreg(addr)));
            } else {
                rewrite_place_index_bases(base, replacements);
            }
            rewrite_operand_index_bases(index, replacements);
        }
        LirPlace::Deref(address) => rewrite_operand_index_bases(address, replacements),
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn collect_place_vregs(place: &LirPlace, out: &mut Vec<VRegId>) {
    match place {
        LirPlace::VReg(vreg) => push_unique_vreg(out, *vreg),
        LirPlace::Deref(address) => collect_operand_vregs(address, out),
        LirPlace::Index { base, index, .. } => {
            collect_place_vregs(base, out);
            collect_operand_vregs(index, out);
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn collect_operand_vregs(operand: &LirOperand, out: &mut Vec<VRegId>) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => collect_place_vregs(place, out),
        LirOperand::Const(_) => {}
    }
}

fn push_unique_vreg(vregs: &mut Vec<VRegId>, vreg: VRegId) {
    if !vregs.contains(&vreg) {
        vregs.push(vreg);
    }
}

pub(super) fn index_place_element(place: &LirPlace) -> Option<ScalarType> {
    match place {
        LirPlace::Index { element, .. } => Some(*element),
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) | LirPlace::Deref(_) => {
            None
        }
    }
}
