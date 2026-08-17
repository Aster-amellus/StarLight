mod block_cleanup;
mod copy_propagation;
mod dead_code_elim;
mod load_use_schedule;

use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::lir::{
    LirBlock, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement,
    LirTerminator, VRegId,
};
use crate::mir::core::expr::binary_operation_is_total_for_i32_rhs;

pub fn run_lir_cleanup(program: &mut LirProgram) -> Result<(), CompileError> {
    for function in &mut program.functions {
        cleanup_function(function);
    }
    Ok(())
}

fn cleanup_function(function: &mut LirFunction) {
    loop {
        let mut changed = false;
        for (_, block) in function.blocks.iter_mut() {
            changed |= block_cleanup::cleanup_block(block);
        }
        changed |= load_use_schedule::schedule_loads(function);
        changed |= dead_code_elim::remove_dead_vreg_assignments(function);
        if !changed {
            break;
        }
    }
}

fn rvalue_reads_memory(rvalue: &LirRvalue) -> bool {
    match rvalue {
        LirRvalue::Load(_) | LirRvalue::LoadPointer { .. } => true,
        LirRvalue::Use(operand) => operand_reads_memory(operand),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => operand_reads_memory(arg),
        LirRvalue::Binary { lhs, rhs, .. } => {
            operand_reads_memory(lhs) || operand_reads_memory(rhs)
        }
        // Forming an indexed address evaluates its address operands. A
        // memory-valued nested operand is therefore an actual read even
        // though the outer operation is AddressOf rather than Load.
        LirRvalue::AddressOf(place) => place_address_reads_memory(place),
    }
}

fn operand_reads_memory(operand: &LirOperand) -> bool {
    match operand {
        LirOperand::Const(_) => false,
        LirOperand::Copy(place) | LirOperand::Move(place) => place_value_reads_memory(place),
    }
}

fn place_value_reads_memory(place: &LirPlace) -> bool {
    matches!(
        place,
        LirPlace::Deref(_) | LirPlace::Index { .. } | LirPlace::PointerIndex { .. }
    )
}

fn place_address_reads_memory(place: &LirPlace) -> bool {
    match place {
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => false,
        LirPlace::Deref(address) => operand_reads_memory(address),
        LirPlace::Index { base, index, .. } | LirPlace::PointerIndex { base, index, .. } => {
            place_address_reads_memory(base) || operand_reads_memory(index)
        }
    }
}

fn rvalue_is_total(rvalue: &LirRvalue) -> bool {
    match rvalue {
        LirRvalue::Binary { op, rhs, ty, .. } => {
            let rhs_i32 = match rhs {
                LirOperand::Const(ConstValue::I32(value)) => Some(*value),
                LirOperand::Const(
                    ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
                )
                | LirOperand::Copy(_)
                | LirOperand::Move(_) => None,
            };
            binary_operation_is_total_for_i32_rhs(*op, *ty, rhs_i32)
        }
        LirRvalue::Use(_)
        | LirRvalue::Unary { .. }
        | LirRvalue::Cast { .. }
        | LirRvalue::AddressOf(_) => true,
        // This private predicate is intentionally conservative on its own:
        // explicit loads are observable memory evaluation, not total scalar
        // computation. Current callers also reject them through the memory
        // effect gate or an explicit match arm.
        LirRvalue::Load(_) | LirRvalue::LoadPointer { .. } => false,
    }
}

/// A load may move only across rvalues that have neither address-computation
/// reads nor partial scalar operations.
fn rvalue_is_reorderable_before_load(rvalue: &LirRvalue) -> bool {
    !rvalue_reads_memory(rvalue) && !rvalue_contains_move(rvalue) && rvalue_is_total(rvalue)
}

/// Dead LIR assignments may be removed when they are total and do not contain
/// non-replaceable address-input reads. Ordinary Copy loads remain replaceable
/// value reads; Move, explicit Load, and memory-valued AddressOf stay live.
fn rvalue_is_removable(rvalue: &LirRvalue) -> bool {
    match rvalue {
        LirRvalue::Load(_) | LirRvalue::LoadPointer { .. } => false,
        LirRvalue::AddressOf(place) => {
            !place_address_reads_memory(place) && !place_contains_move(place)
        }
        LirRvalue::Use(operand) => operand_evaluation_is_discardable(operand),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            operand_evaluation_is_discardable(arg)
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            operand_evaluation_is_discardable(lhs)
                && operand_evaluation_is_discardable(rhs)
                && rvalue_is_total(rvalue)
        }
    }
}

fn operand_evaluation_is_discardable(operand: &LirOperand) -> bool {
    match operand {
        LirOperand::Const(_) => true,
        LirOperand::Copy(place) => !place_contains_move(place),
        LirOperand::Move(_) => false,
    }
}

fn rvalue_contains_move(rvalue: &LirRvalue) -> bool {
    match rvalue {
        LirRvalue::Use(operand) => operand_contains_move(operand),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => operand_contains_move(arg),
        LirRvalue::Binary { lhs, rhs, .. } => {
            operand_contains_move(lhs) || operand_contains_move(rhs)
        }
        LirRvalue::AddressOf(place)
        | LirRvalue::Load(place)
        | LirRvalue::LoadPointer { place, .. } => place_contains_move(place),
    }
}

fn operand_contains_move(operand: &LirOperand) -> bool {
    match operand {
        LirOperand::Move(_) => true,
        LirOperand::Copy(place) => place_contains_move(place),
        LirOperand::Const(_) => false,
    }
}

fn place_contains_move(place: &LirPlace) -> bool {
    match place {
        LirPlace::Deref(address) => operand_contains_move(address),
        LirPlace::Index { base, index, .. } | LirPlace::PointerIndex { base, index, .. } => {
            place_contains_move(base) || operand_contains_move(index)
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => false,
    }
}
