use std::collections::HashMap;

use super::copy_propagation::copy_vreg;
use super::local_cse::place_key;
use super::*;

pub(super) fn hoist_repeated_index_bases(function: &mut LirFunction) -> bool {
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        let mut rewritten = Vec::with_capacity(block.statements.len());
        for mut statement in block.statements.drain(..) {
            let bases = repeated_index_bases(&statement);
            if bases.is_empty() {
                rewritten.push(statement);
                continue;
            }

            let mut replacements = HashMap::<String, VRegId>::new();
            for (key, place) in bases {
                let Some(element) = index_place_element(&place) else {
                    continue;
                };
                let addr = function.vregs.push(crate::lir::VRegDecl {
                    name: Some("row.addr".to_string()),
                    ty: crate::mir::MirType::Pointer { pointee: element },
                    kind: crate::mir::LocalKind::Temp,
                    source: None,
                });
                replacements.insert(key, addr);
                rewritten.push(LirStatement::Assign {
                    place: LirPlace::VReg(addr),
                    rvalue: LirRvalue::AddressOf(place),
                });
            }

            if replacements.is_empty() {
                rewritten.push(statement);
                continue;
            }
            rewrite_statement_index_bases(&mut statement, &replacements);
            rewritten.push(statement);
            changed = true;
        }
        block.statements = rewritten;
    }
    changed
}

pub(super) fn repeated_index_bases(statement: &LirStatement) -> Vec<(String, LirPlace)> {
    let mut counts = HashMap::<String, (usize, LirPlace)>::new();
    collect_statement_index_bases(statement, &mut counts);
    let mut bases = counts
        .into_iter()
        .filter_map(|(key, (count, place))| (count > 1).then_some((key, place)))
        .collect::<Vec<_>>();
    bases.sort_by(|lhs, rhs| lhs.0.cmp(&rhs.0));
    bases
}

pub(super) fn collect_statement_index_bases(
    statement: &LirStatement,
    counts: &mut HashMap<String, (usize, LirPlace)>,
) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            collect_place_index_bases(place, counts);
            collect_rvalue_index_bases(rvalue, counts);
        }
        LirStatement::Store { address, value, .. } => {
            collect_operand_index_bases(address, counts);
            collect_operand_index_bases(value, counts);
        }
        LirStatement::ZeroInit { place, .. } => collect_place_index_bases(place, counts),
    }
}

pub(super) fn collect_rvalue_index_bases(
    rvalue: &LirRvalue,
    counts: &mut HashMap<String, (usize, LirPlace)>,
) {
    match rvalue {
        LirRvalue::Use(operand) => collect_operand_index_bases(operand, counts),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            collect_operand_index_bases(arg, counts);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            collect_operand_index_bases(lhs, counts);
            collect_operand_index_bases(rhs, counts);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            collect_place_index_bases(place, counts);
        }
    }
}

pub(super) fn collect_operand_index_bases(
    operand: &LirOperand,
    counts: &mut HashMap<String, (usize, LirPlace)>,
) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            collect_place_index_bases(place, counts);
        }
        LirOperand::Const(_) => {}
    }
}

pub(super) fn collect_place_index_bases(
    place: &LirPlace,
    counts: &mut HashMap<String, (usize, LirPlace)>,
) {
    match place {
        LirPlace::Index { base, index, .. } => {
            if matches!(base.as_ref(), LirPlace::Index { .. }) {
                let key = place_key(base);
                counts
                    .entry(key)
                    .and_modify(|(count, _)| *count += 1)
                    .or_insert((1, base.as_ref().clone()));
            }
            collect_place_index_bases(base, counts);
            collect_operand_index_bases(index, counts);
        }
        LirPlace::Deref(address) => collect_operand_index_bases(address, counts),
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

pub(super) fn rewrite_statement_index_bases(
    statement: &mut LirStatement,
    replacements: &HashMap<String, VRegId>,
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
    replacements: &HashMap<String, VRegId>,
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
    replacements: &HashMap<String, VRegId>,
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
    replacements: &HashMap<String, VRegId>,
) {
    match place {
        LirPlace::Index { base, index, .. } => {
            let key = place_key(base);
            if let Some(addr) = replacements.get(&key).copied() {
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

pub(super) fn index_place_element(place: &LirPlace) -> Option<ScalarType> {
    match place {
        LirPlace::Index { element, .. } => Some(*element),
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) | LirPlace::Deref(_) => {
            None
        }
    }
}
