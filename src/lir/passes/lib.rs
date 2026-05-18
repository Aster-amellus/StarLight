mod address_hoist;
mod block_cleanup;
mod copy_propagation;
mod dead_code_elim;
mod load_use_schedule;
mod local_cse;
mod rvalue_simplify;

use crate::error::CompileError;
use crate::hir::types::{ConstValue, ScalarType};
use crate::lir::{
    LirBlock, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement,
    LirTerminator, VRegId,
};
use crate::mir::{MirBinaryOp, MirUnaryOp};

pub fn run_lir_cleanup(program: &mut LirProgram) -> Result<(), CompileError> {
    for function in &mut program.functions {
        cleanup_function(function);
    }
    Ok(())
}

fn cleanup_function(function: &mut LirFunction) {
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
