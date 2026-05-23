pub mod bit_loop;
pub mod bit_pack;
pub mod bool_branch;
pub mod bool_canonical;
pub mod call_cse;
pub mod cfg;
pub mod const_fold;
pub mod copy_prop;
pub mod cse_local;
pub mod dead_store;
pub mod dead_temp;
pub mod defer_zero_init;
pub mod digit_extract;
pub mod function_dce;
pub mod inline_const_return;
pub mod inline_small;
pub mod inst_simplify;
pub mod licm;
pub mod load_materialize;
pub mod load_store;
pub mod loop_address;
pub mod loop_bound;
pub mod loop_call_hoist;
pub mod loop_const;
pub mod loop_global;
pub mod loop_rotate;
pub mod loop_simplify;
pub mod loop_unroll;
pub mod pipeline;
pub mod reduction_expand;
pub mod rem_abs;
pub mod rem_eq_zero_to_bitand;
pub mod scalar_strength;
pub mod sccp_lite;
pub mod store_back;
pub mod swap_reuse;
pub mod tail_recursion;
pub mod update_store;
pub mod zero_init_loop;

use crate::error::CompileError;
use crate::mir::MirProgram;
use crate::mir::pass_manager::{
    MirPassContext, MirPassDebugOptions, PreservedAnalyses, run_mir_pipeline,
};

pub trait MirPass {
    fn name(&self) -> &'static str;
    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError>;

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        _ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        self.run(program)?;
        Ok(PreservedAnalyses::None)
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

pub fn lower_large_zero_inits(program: &mut MirProgram) -> Result<(), CompileError> {
    let mut large_zero_init = zero_init_loop::LargeZeroInitLoop;
    large_zero_init.run(program)
}
