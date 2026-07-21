pub mod bool_branch;
pub mod bool_canonical;
#[path = "ipo/bounded_power_ladder.rs"]
pub mod bounded_power_ladder;
#[path = "memory/bounded_sroa.rs"]
pub mod bounded_sroa;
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
pub mod if_to_switch;
#[path = "ipo/constant_return_inlining.rs"]
pub mod inline_const_return;
#[path = "ipo/inlining.rs"]
pub mod inline_small;
#[path = "loop/invariant_motion.rs"]
pub(crate) mod invariant_motion;
pub mod licm;
#[path = "memory/repeated_load_materialization.rs"]
pub mod load_materialize;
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
#[path = "loop/first_guard_peeling.rs"]
pub mod loop_first_guard;
pub mod loop_global;
#[path = "loop/global_scalar_promotion.rs"]
pub mod loop_global_promotion;
pub mod loop_group;
#[path = "loop/invariant_load_materialization.rs"]
pub mod loop_invariant_load;
#[path = "loop/modular_recurrence_collapse.rs"]
pub mod loop_modular_recurrence;
pub mod loop_overwrite;
#[path = "loop/polyhedral_detect.rs"]
pub mod loop_polyhedral_detect;
#[path = "loop/polyhedral_fusion.rs"]
pub mod loop_polyhedral_fusion;
#[path = "loop/polyhedral_interchange.rs"]
pub mod loop_polyhedral_interchange;
#[path = "loop/pure_call_cse.rs"]
pub mod loop_pure_call_cse;
#[path = "loop/repeat_overwrite.rs"]
pub mod loop_repeat_overwrite;
#[path = "loop/simple_unroll.rs"]
pub mod loop_simple_unroll;
pub mod loop_simplify;
#[path = "loop/stencil_interior_versioning.rs"]
pub mod loop_stencil_interior_versioning;
pub mod loop_tail_exit;
#[path = "loop/unroll_and_jam.rs"]
pub mod loop_unroll_and_jam;
#[path = "memory/common.rs"]
pub(crate) mod memory_common;
pub mod pipeline;
pub mod scalar_canonicalization;
pub mod scalar_strength;
#[path = "memory/store_back_elimination.rs"]
pub mod store_back;
#[path = "ipo/tail_recursion.rs"]
pub mod tail_recursion;
#[path = "memory/store_address_reuse.rs"]
pub mod update_store;
#[path = "memory/large_zero_init_lowering.rs"]
pub mod zero_init_loop;

use crate::error::CompileError;
use crate::mir::MirProgram;
use crate::mir::pass_manager::{
    MirPassContext, MirPassDebugOptions, PreservedAnalyses, run_mir_pipeline,
};
use crate::mir::passes::framework::PassInfo;

pub trait MirPass {
    fn info(&self) -> PassInfo;

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError>;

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
    let mut passes = pipeline::o1_pipeline();
    let mut ctx = MirPassContext::new(debug);
    run_mir_pipeline(program, &mut passes, &mut ctx)
}

pub fn run_required_pre_ssa_lowering(program: &mut MirProgram) -> Result<(), CompileError> {
    let mut large_zero_init = zero_init_loop::LargeZeroInitLoop;
    large_zero_init.run(program)
}
