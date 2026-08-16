use std::collections::HashMap;

use super::*;

pub(super) fn rewrite_terminator(
    terminator: &mut LirTerminator,
    copies: &mut HashMap<u32, VRegId>,
) {
    match terminator {
        LirTerminator::SwitchBool { discr, .. } => rewrite_operand(discr, copies),
        LirTerminator::SwitchInt { discr, .. } => rewrite_operand(discr, copies),
        LirTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, copies);
            }
            if let Some(destination) = destination {
                rewrite_place_address_operands(destination, copies);
                if let LirPlace::VReg(vreg) = destination {
                    kill_vreg(*vreg, copies);
                }
            }
            copies.clear();
        }
        LirTerminator::Return(Some(value)) => rewrite_operand(value, copies),
        LirTerminator::Goto(_) | LirTerminator::Return(None) | LirTerminator::Unreachable => {}
    }
}

pub(super) fn rewrite_rvalue(rvalue: &mut LirRvalue, copies: &HashMap<u32, VRegId>) {
    match rvalue {
        LirRvalue::Use(operand) => rewrite_operand(operand, copies),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            rewrite_operand(arg, copies);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, copies);
            rewrite_operand(rhs, copies);
        }
        LirRvalue::AddressOf(place)
        | LirRvalue::Load(place)
        | LirRvalue::LoadPointer { place, .. } => {
            rewrite_place_address_operands(place, copies);
        }
    }
}

pub(super) fn rewrite_operand(operand: &mut LirOperand, copies: &HashMap<u32, VRegId>) {
    match operand {
        LirOperand::Copy(place) => {
            if let LirPlace::VReg(vreg) = place.as_ref() {
                if let Some(replacement) = copy_target(*vreg, copies) {
                    **place = LirPlace::VReg(replacement);
                    return;
                }
            }
            rewrite_place_address_operands(place, copies);
        }
        // Replacing `move copied` with `move source` would consume different
        // storage. The cleanup has no ownership proof that permits retargeting
        // either the moved place or address operands evaluated as part of it.
        LirOperand::Move(_) => {}
        LirOperand::Const(_) => {}
    }
}

pub(super) fn rewrite_place_address_operands(place: &mut LirPlace, copies: &HashMap<u32, VRegId>) {
    match place {
        LirPlace::Deref(address) => rewrite_operand(address, copies),
        LirPlace::Index { base, index, .. } | LirPlace::PointerIndex { base, index, .. } => {
            rewrite_place_address_operands(base, copies);
            rewrite_operand(index, copies);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

pub(super) fn copy_target(vreg: VRegId, copies: &HashMap<u32, VRegId>) -> Option<VRegId> {
    let mut current = vreg;
    let mut seen = Vec::new();
    while let Some(next) = copies.get(&current.raw()).copied() {
        if seen.contains(&next.raw()) {
            return Some(current);
        }
        seen.push(current.raw());
        current = next;
    }
    if current == vreg { None } else { Some(current) }
}

pub(super) fn kill_vreg(vreg: VRegId, copies: &mut HashMap<u32, VRegId>) {
    copies.retain(|dst, src| *dst != vreg.raw() && *src != vreg);
}
