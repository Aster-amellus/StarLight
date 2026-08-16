use super::*;

pub(super) fn assignment_is_self_copy(place: &LirPlace, rvalue: &LirRvalue) -> bool {
    let LirPlace::VReg(dst) = place else {
        return false;
    };
    let LirRvalue::Use(LirOperand::Copy(src)) = rvalue else {
        return false;
    };
    matches!(src.as_ref(), LirPlace::VReg(src) if src == dst)
}

pub(super) fn remove_dead_vreg_assignments(function: &mut LirFunction) -> bool {
    let mut removed_any = false;
    loop {
        let uses = vreg_use_counts(function);
        let mut changed = false;
        for (_, block) in function.blocks.iter_mut() {
            let old_len = block.statements.len();
            block.statements.retain(|statement| {
                !matches!(
                    statement,
                    LirStatement::Assign {
                        place: LirPlace::VReg(vreg),
                        rvalue,
                    } if assignment_is_self_copy(&LirPlace::VReg(*vreg), rvalue)
                        || uses.get(vreg.raw() as usize).copied().unwrap_or(0) == 0
                            && rvalue_is_removable(rvalue)
                )
            });
            changed |= block.statements.len() != old_len;
        }
        removed_any |= changed;
        if !changed {
            break;
        }
    }
    removed_any
}

pub(super) fn vreg_use_counts(function: &LirFunction) -> Vec<usize> {
    let mut counts = vec![0; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            count_statement_uses(statement, &mut counts);
        }
        count_terminator_uses(&block.terminator, &mut counts);
    }
    counts
}

pub(super) fn count_statement_uses(statement: &LirStatement, counts: &mut [usize]) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            count_rvalue_uses(rvalue, counts);
            count_place_address_uses(place, counts);
        }
        LirStatement::Store { address, value, .. } => {
            count_operand_uses(address, counts);
            count_operand_uses(value, counts);
        }
        LirStatement::StorePointer { place, value, .. } => {
            count_place_address_uses(place, counts);
            count_operand_uses(value, counts);
        }
        LirStatement::ZeroInit { place, .. } => count_place_address_uses(place, counts),
    }
}

pub(super) fn count_terminator_uses(terminator: &LirTerminator, counts: &mut [usize]) {
    match terminator {
        LirTerminator::SwitchBool { discr, .. } => count_operand_uses(discr, counts),
        LirTerminator::SwitchInt { discr, .. } => count_operand_uses(discr, counts),
        LirTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                count_operand_uses(arg, counts);
            }
            if let Some(destination) = destination {
                count_place_address_uses(destination, counts);
            }
        }
        LirTerminator::Return(Some(value)) => count_operand_uses(value, counts),
        LirTerminator::Goto(_) | LirTerminator::Return(None) | LirTerminator::Unreachable => {}
    }
}

pub(super) fn count_rvalue_uses(rvalue: &LirRvalue, counts: &mut [usize]) {
    match rvalue {
        LirRvalue::Use(operand) => count_operand_uses(operand, counts),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            count_operand_uses(arg, counts);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            count_operand_uses(lhs, counts);
            count_operand_uses(rhs, counts);
        }
        LirRvalue::AddressOf(place)
        | LirRvalue::Load(place)
        | LirRvalue::LoadPointer { place, .. } => {
            count_place_address_uses(place, counts);
        }
    }
}

pub(super) fn count_operand_uses(operand: &LirOperand, counts: &mut [usize]) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            count_place_value_uses(place, counts);
        }
        LirOperand::Const(_) => {}
    }
}

pub(super) fn count_place_value_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::VReg(vreg) => {
            if let Some(count) = counts.get_mut(vreg.raw() as usize) {
                *count += 1;
            }
        }
        LirPlace::Deref(address) => count_operand_uses(address, counts),
        LirPlace::Index { base, index, .. } | LirPlace::PointerIndex { base, index, .. } => {
            count_place_address_uses(base, counts);
            count_operand_uses(index, counts);
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

pub(super) fn count_place_address_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::Deref(address) => count_operand_uses(address, counts),
        LirPlace::Index { base, index, .. } | LirPlace::PointerIndex { base, index, .. } => {
            count_place_address_uses(base, counts);
            count_operand_uses(index, counts);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}
