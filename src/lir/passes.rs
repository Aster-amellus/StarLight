use std::collections::HashMap;

use crate::error::CompileError;
use crate::lir::{
    LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement, LirTerminator, VRegId,
};

pub fn run_lir_cleanup(program: &mut LirProgram) -> Result<(), CompileError> {
    for function in &mut program.functions {
        cleanup_function(function);
    }
    Ok(())
}

fn cleanup_function(function: &mut LirFunction) {
    for (_, block) in function.blocks.iter_mut() {
        cleanup_block(block);
    }
    remove_dead_vreg_assignments(function);
}

fn cleanup_block(block: &mut crate::lir::LirBlock) {
    let mut copies = HashMap::<u32, VRegId>::new();
    for statement in &mut block.statements {
        match statement {
            LirStatement::Assign { place, rvalue } => {
                rewrite_rvalue(rvalue, &copies);
                rewrite_place_address_operands(place, &copies);
                if let LirPlace::VReg(vreg) = place {
                    kill_vreg(*vreg, &mut copies);
                    if let LirRvalue::Use(LirOperand::Copy(src)) = rvalue {
                        if let LirPlace::VReg(src) = src.as_ref() {
                            if *src != *vreg {
                                copies.insert(vreg.raw(), *src);
                            }
                        }
                    }
                }
            }
            LirStatement::Store { address, value, .. } => {
                rewrite_operand(address, &copies);
                rewrite_operand(value, &copies);
            }
            LirStatement::ZeroInit { place, .. } => {
                rewrite_place_address_operands(place, &copies);
            }
        }
    }
    rewrite_terminator(&mut block.terminator, &mut copies);
}

fn remove_dead_vreg_assignments(function: &mut LirFunction) {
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
                    } if uses.get(vreg.raw() as usize).copied().unwrap_or(0) == 0
                        && removable_rvalue(rvalue)
                )
            });
            changed |= block.statements.len() != old_len;
        }
        if !changed {
            break;
        }
    }
}

fn rewrite_terminator(terminator: &mut LirTerminator, copies: &mut HashMap<u32, VRegId>) {
    match terminator {
        LirTerminator::SwitchBool { discr, .. } => rewrite_operand(discr, copies),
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

fn rewrite_rvalue(rvalue: &mut LirRvalue, copies: &HashMap<u32, VRegId>) {
    match rvalue {
        LirRvalue::Use(operand) => rewrite_operand(operand, copies),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            rewrite_operand(arg, copies);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, copies);
            rewrite_operand(rhs, copies);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            rewrite_place_address_operands(place, copies);
        }
    }
}

fn rewrite_operand(operand: &mut LirOperand, copies: &HashMap<u32, VRegId>) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            if let LirPlace::VReg(vreg) = place.as_ref() {
                if let Some(replacement) = copy_target(*vreg, copies) {
                    **place = LirPlace::VReg(replacement);
                    return;
                }
            }
            rewrite_place_address_operands(place, copies);
        }
        LirOperand::Const(_) => {}
    }
}

fn rewrite_place_address_operands(place: &mut LirPlace, copies: &HashMap<u32, VRegId>) {
    match place {
        LirPlace::Deref(address) => rewrite_operand(address, copies),
        LirPlace::Index { base, index, .. } => {
            rewrite_place_address_operands(base, copies);
            rewrite_operand(index, copies);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn copy_target(vreg: VRegId, copies: &HashMap<u32, VRegId>) -> Option<VRegId> {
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

fn kill_vreg(vreg: VRegId, copies: &mut HashMap<u32, VRegId>) {
    copies.retain(|dst, src| *dst != vreg.raw() && *src != vreg);
}

fn vreg_use_counts(function: &LirFunction) -> Vec<usize> {
    let mut counts = vec![0; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            count_statement_uses(statement, &mut counts);
        }
        count_terminator_uses(&block.terminator, &mut counts);
    }
    counts
}

fn count_statement_uses(statement: &LirStatement, counts: &mut [usize]) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            count_rvalue_uses(rvalue, counts);
            count_place_address_uses(place, counts);
        }
        LirStatement::Store { address, value, .. } => {
            count_operand_uses(address, counts);
            count_operand_uses(value, counts);
        }
        LirStatement::ZeroInit { place, .. } => count_place_address_uses(place, counts),
    }
}

fn count_terminator_uses(terminator: &LirTerminator, counts: &mut [usize]) {
    match terminator {
        LirTerminator::SwitchBool { discr, .. } => count_operand_uses(discr, counts),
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

fn count_rvalue_uses(rvalue: &LirRvalue, counts: &mut [usize]) {
    match rvalue {
        LirRvalue::Use(operand) => count_operand_uses(operand, counts),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            count_operand_uses(arg, counts);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            count_operand_uses(lhs, counts);
            count_operand_uses(rhs, counts);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            count_place_address_uses(place, counts);
        }
    }
}

fn count_operand_uses(operand: &LirOperand, counts: &mut [usize]) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            count_place_value_uses(place, counts);
        }
        LirOperand::Const(_) => {}
    }
}

fn count_place_value_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::VReg(vreg) => {
            if let Some(count) = counts.get_mut(vreg.raw() as usize) {
                *count += 1;
            }
        }
        LirPlace::Deref(address) => count_operand_uses(address, counts),
        LirPlace::Index { base, index, .. } => {
            count_place_address_uses(base, counts);
            count_operand_uses(index, counts);
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn count_place_address_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::Deref(address) => count_operand_uses(address, counts),
        LirPlace::Index { base, index, .. } => {
            count_place_address_uses(base, counts);
            count_operand_uses(index, counts);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn removable_rvalue(rvalue: &LirRvalue) -> bool {
    match rvalue {
        LirRvalue::Use(_)
        | LirRvalue::Unary { .. }
        | LirRvalue::Binary { .. }
        | LirRvalue::Cast { .. }
        | LirRvalue::AddressOf(_) => true,
        LirRvalue::Load(_) => false,
    }
}
