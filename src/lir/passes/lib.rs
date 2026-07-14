mod address_hoist;
mod block_cleanup;
mod copy_propagation;
mod dead_code_elim;
mod load_use_schedule;

use crate::error::CompileError;
use crate::hir::types::ScalarType;
use crate::lir::{
    LirBlock, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement,
    LirTerminator, VRegId,
};

pub fn run_lir_cleanup(program: &mut LirProgram) -> Result<(), CompileError> {
    for function in &mut program.functions {
        cleanup_function(function);
    }
    Ok(())
}

fn cleanup_function(function: &mut LirFunction) {
    // Loop-wide address hoisting has a bounded register-pressure budget. Run
    // it once so the cleanup fixed point cannot replenish that budget.
    address_hoist::hoist_loop_invariant_index_bases(function);
    loop {
        let mut changed = false;
        changed |= address_hoist::hoist_repeated_index_bases(function);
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
