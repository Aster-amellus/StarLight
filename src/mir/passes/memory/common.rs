use crate::mir::core::visit::{visit_operand_locals, visit_place_read_locals};
use crate::mir::{BasicBlock, BasicBlockId, LocalId, Operand, Place, Terminator};

pub(crate) fn forward_successors(
    block_id: BasicBlockId,
    block: &BasicBlock,
    pred_count: &[usize],
) -> Vec<BasicBlockId> {
    unique_forward_successor(block_id, block, pred_count)
        .map(|target| vec![target])
        .unwrap_or_default()
}

pub(crate) fn unique_forward_successor(
    block_id: BasicBlockId,
    block: &BasicBlock,
    pred_count: &[usize],
) -> Option<BasicBlockId> {
    let Terminator::Goto(target) = block.terminator else {
        return None;
    };
    if target.raw() <= block_id.raw() {
        return None;
    }
    pred_count
        .get(target.raw() as usize)
        .is_some_and(|count| *count == 1)
        .then_some(target)
}

pub(crate) fn local_uses_in_operand(operand: &Operand) -> Vec<LocalId> {
    let mut out = Vec::new();
    visit_operand_locals(operand, &mut |local| push_unique(&mut out, local));
    out
}

pub(crate) fn local_uses_in_place(place: &Place) -> Vec<LocalId> {
    let mut out = Vec::new();
    visit_place_read_locals(place, &mut |local| push_unique(&mut out, local));
    out
}

pub(crate) fn operand_mentions_local(operand: &Operand, expected: LocalId) -> bool {
    let mut found = false;
    visit_operand_locals(operand, &mut |local| {
        found |= local == expected;
    });
    found
}

pub(crate) fn place_mentions_local(place: &Place, expected: LocalId) -> bool {
    let mut found = false;
    visit_place_read_locals(place, &mut |local| {
        found |= local == expected;
    });
    found
}

fn push_unique(out: &mut Vec<LocalId>, local: LocalId) {
    if !out.contains(&local) {
        out.push(local);
    }
}
