use super::*;

pub(super) fn schedule_loads(function: &mut LirFunction) -> bool {
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        changed |= schedule_block(block);
    }
    changed
}

fn schedule_block(block: &mut LirBlock) -> bool {
    let mut changed = false;
    let mut index = 0;
    while index < block.statements.len() {
        if !is_vreg_load(&block.statements[index]) {
            index += 1;
            continue;
        }
        let mut target = index;
        while target > 0
            && can_swap_load_before(&block.statements[index], &block.statements[target - 1])
        {
            target -= 1;
        }
        if target != index {
            let statement = block.statements.remove(index);
            block.statements.insert(target, statement);
            changed = true;
            index = target + 1;
        } else {
            index += 1;
        }
    }
    changed
}

fn is_vreg_load(statement: &LirStatement) -> bool {
    matches!(
        statement,
        LirStatement::Assign {
            place: LirPlace::VReg(_),
            rvalue: LirRvalue::Load(_) | LirRvalue::LoadPointer { .. },
        }
    )
}

fn can_swap_load_before(load: &LirStatement, previous: &LirStatement) -> bool {
    let LirStatement::Assign {
        place: LirPlace::VReg(load_dst),
        rvalue:
            LirRvalue::Load(load_place)
            | LirRvalue::LoadPointer {
                place: load_place, ..
            },
    } = load
    else {
        return false;
    };
    if place_contains_move(load_place) {
        return false;
    }
    let LirStatement::Assign {
        place: LirPlace::VReg(prev_dst),
        rvalue: prev_rvalue,
    } = previous
    else {
        return false;
    };
    if !rvalue_is_reorderable_before_load(prev_rvalue) {
        return false;
    }
    if prev_dst == load_dst {
        return false;
    }
    let load_addr_uses = place_address_vregs(load_place);
    if load_addr_uses.contains(prev_dst) {
        return false;
    }
    let prev_uses = rvalue_vregs(prev_rvalue);
    !prev_uses.contains(load_dst)
}

fn rvalue_vregs(rvalue: &LirRvalue) -> Vec<VRegId> {
    let mut out = Vec::new();
    collect_rvalue_vregs(rvalue, &mut out);
    out
}

fn place_address_vregs(place: &LirPlace) -> Vec<VRegId> {
    let mut out = Vec::new();
    collect_place_address_vregs(place, &mut out);
    out
}

fn collect_rvalue_vregs(rvalue: &LirRvalue, out: &mut Vec<VRegId>) {
    match rvalue {
        LirRvalue::Use(operand) => collect_operand_vregs(operand, out),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            collect_operand_vregs(arg, out);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            collect_operand_vregs(lhs, out);
            collect_operand_vregs(rhs, out);
        }
        LirRvalue::AddressOf(place)
        | LirRvalue::Load(place)
        | LirRvalue::LoadPointer { place, .. } => {
            collect_place_address_vregs(place, out);
        }
    }
}

fn collect_operand_vregs(operand: &LirOperand, out: &mut Vec<VRegId>) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => collect_place_value_vregs(place, out),
        LirOperand::Const(_) => {}
    }
}

fn collect_place_value_vregs(place: &LirPlace, out: &mut Vec<VRegId>) {
    match place {
        LirPlace::VReg(vreg) => push_unique_vreg(out, *vreg),
        LirPlace::Deref(address) => collect_operand_vregs(address, out),
        LirPlace::Index { base, index, .. } | LirPlace::PointerIndex { base, index, .. } => {
            collect_place_address_vregs(base, out);
            collect_operand_vregs(index, out);
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn collect_place_address_vregs(place: &LirPlace, out: &mut Vec<VRegId>) {
    match place {
        LirPlace::Deref(address) => collect_operand_vregs(address, out),
        LirPlace::Index { base, index, .. } | LirPlace::PointerIndex { base, index, .. } => {
            collect_place_address_vregs(base, out);
            collect_operand_vregs(index, out);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn push_unique_vreg(out: &mut Vec<VRegId>, vreg: VRegId) {
    if !out.contains(&vreg) {
        out.push(vreg);
    }
}
