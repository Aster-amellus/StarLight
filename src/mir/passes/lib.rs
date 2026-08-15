#[path = "ipo/bounded_power_ladder.rs"]
pub mod bounded_power_ladder;
#[path = "ipo/pure_call_cse.rs"]
pub mod call_cse;
pub mod cfg;
pub mod const_fold;
pub mod copy_prop;
pub mod counters;
pub mod cse_local;
#[path = "memory/dead_store_elimination.rs"]
pub mod dead_store;
pub mod dead_temp;
#[path = "memory/defer_zero_initialization.rs"]
pub mod defer_zero_init;
#[path = "memory/dominated_load_cse.rs"]
pub mod dominated_load_cse;
pub mod framework;
#[path = "ipo/function_dce.rs"]
pub mod function_dce;
#[path = "memory/global_initializer_store_elimination.rs"]
pub mod global_initializer_store_elim;
#[path = "ipo/inlining.rs"]
pub mod inline_small;
pub mod licm;
#[path = "memory/load_store_forwarding.rs"]
pub mod load_store;
#[path = "loop/address_strength_reduction.rs"]
pub mod loop_address;
#[path = "loop/bitwise_digit_reduction.rs"]
pub mod loop_bitwise_digit_reduction;
#[path = "loop/branch_reduction_jam.rs"]
pub mod loop_branch_reduction_jam;
#[path = "loop/branchless_reduction.rs"]
pub mod loop_branchless_reduction;
#[path = "loop/carried_store_forwarding.rs"]
pub mod loop_carried_store_forwarding;
#[path = "loop/domain_partition.rs"]
pub mod loop_domain_partition;
pub mod loop_global;
pub mod loop_group;
pub mod loop_overwrite;
#[path = "loop/pure_call_cse.rs"]
pub mod loop_pure_call_cse;
#[path = "loop/repeat_overwrite.rs"]
pub mod loop_repeat_overwrite;
#[path = "loop/simple_unroll.rs"]
pub mod loop_simple_unroll;
pub mod loop_simplify;
#[path = "loop/state_recurrence.rs"]
pub mod loop_state_recurrence;
#[path = "loop/stencil_interior_versioning.rs"]
pub mod loop_stencil_interior_versioning;
pub mod loop_tail_exit;
#[path = "loop/unroll_and_jam.rs"]
pub mod loop_unroll_and_jam;
#[path = "memory/common.rs"]
pub(crate) mod memory_common;
pub mod pipeline;
#[path = "memory/region_scalar_promotion.rs"]
pub mod region_scalar_promotion;
pub mod scalar_canonicalization;
#[path = "ipo/structural_recursion.rs"]
pub mod structural_recursion;
#[path = "ipo/tail_recursion.rs"]
pub mod tail_recursion;
#[path = "memory/store_address_reuse.rs"]
pub mod update_store;
#[path = "memory/large_zero_init_lowering.rs"]
pub mod zero_init_loop;

use crate::error::CompileError;
use crate::mir::MirProgram;
use crate::mir::core::visit::function_contains_move;
use crate::mir::pass_manager::{
    MirPassContext, MirPassDebugOptions, PassOutcome, run_mir_pipeline,
};
use crate::mir::passes::framework::PassInfo;

pub trait MirPass {
    fn info(&self) -> PassInfo;

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PassOutcome, CompileError>;

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        let mut ctx = MirPassContext::default();
        self.run_with_context(program, &mut ctx)?;
        Ok(())
    }
}

pub fn run_o1_passes(program: &mut MirProgram) -> Result<(), CompileError> {
    run_o1_passes_with_debug(program, MirPassDebugOptions::default())
}

pub fn run_o1_passes_with_debug(
    program: &mut MirProgram,
    debug: MirPassDebugOptions,
) -> Result<(), CompileError> {
    ensure_o1_ready(program)?;
    let mut passes = pipeline::o1_pipeline();
    let mut ctx = MirPassContext::new(debug);
    run_mir_pipeline(program, &mut passes, &mut ctx)
}

pub fn run_o1_vector_passes_with_debug(
    program: &mut MirProgram,
    debug: MirPassDebugOptions,
) -> Result<(), CompileError> {
    ensure_o1_ready(program)?;
    let mut passes = pipeline::o1_vector_pipeline();
    let mut ctx = MirPassContext::new(debug);
    run_mir_pipeline(program, &mut passes, &mut ctx)
}

fn ensure_o1_ready(program: &MirProgram) -> Result<(), CompileError> {
    if let Some(function) = program
        .functions
        .iter()
        .find(|function| function_contains_move(function))
    {
        return Err(CompileError::new(format!(
            "O1 requires Move-free MIR, but function #{} contains a Move operand",
            function.symbol.raw()
        )));
    }
    Ok(())
}

pub fn run_required_pre_ssa_lowering(program: &mut MirProgram) -> Result<(), CompileError> {
    let mut large_zero_init = zero_init_loop::LargeZeroInitLoop;
    large_zero_init.run(program)?;
    let mut loop_simplify = loop_simplify::LoopSimplify;
    loop_simplify.run(program)
}

pub fn run_required_pre_vector_lowering(program: &mut MirProgram) -> Result<(), CompileError> {
    run_required_pre_ssa_lowering(program)?;
    let mut scalar_cleanup = loop_group::ScalarCleanupPipeline;
    scalar_cleanup.run(program)
}
