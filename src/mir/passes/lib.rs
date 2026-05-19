pub mod bit_pack;
pub mod bool_branch;
pub mod bool_canonical;
pub mod cfg;
pub mod const_fold;
pub mod copy_prop;
pub mod cse_local;
pub mod dead_store;
pub mod dead_temp;
pub mod defer_zero_init;
pub mod digit_extract;
pub mod function_dce;
pub mod inline_small;
pub mod inst_simplify;
pub mod licm;
pub mod load_materialize;
pub mod load_store;
pub mod loop_address;
pub mod loop_unroll;
pub mod reduction_expand;
pub mod rem_abs;
pub mod rem_eq_zero_to_bitand;
pub mod sccp_lite;
pub mod tail_recursion;
pub mod update_store;
pub mod zero_init_loop;

use crate::error::CompileError;
use crate::mir::MirProgram;

pub trait MirPass {
    fn name(&self) -> &'static str;
    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError>;
}

pub fn run_o1_passes(program: &mut MirProgram) -> Result<(), CompileError> {
    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    let mut defer_zero_init = defer_zero_init::DeferZeroInit;
    defer_zero_init.run(program)?;

    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    lower_large_zero_inits(program)?;

    let mut const_fold = const_fold::ConstFold;
    const_fold.run(program)?;

    let mut digit_extract = digit_extract::DigitExtract;
    digit_extract.run(program)?;

    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    let mut inline_small = inline_small::InlineSmall;
    inline_small.run(program)?;

    let mut tail_recursion = tail_recursion::TailRecursionElim;
    tail_recursion.run(program)?;

    let mut inline_small = inline_small::InlineSmall;
    inline_small.run(program)?;

    let mut function_dce = function_dce::FunctionDce;
    function_dce.run(program)?;

    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    let mut inst_simplify = inst_simplify::InstSimplify;
    inst_simplify.run(program)?;

    let mut copy_prop = copy_prop::CopyProp;
    copy_prop.run(program)?;

    let mut sccp_lite = sccp_lite::SccpLite;
    sccp_lite.run(program)?;

    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    let mut const_fold = const_fold::ConstFold;
    const_fold.run(program)?;

    let mut cse_local = cse_local::CseLocal;
    cse_local.run(program)?;

    let mut load_store = load_store::LoadStoreForward;
    load_store.run(program)?;

    let mut update_store = update_store::ReuseUpdateStoreAddress;
    update_store.run(program)?;

    let mut dead_store = dead_store::DeadStoreElim;
    dead_store.run(program)?;

    let mut licm = licm::LicmLite;
    licm.run(program)?;

    let mut loop_address = loop_address::LoopAddressStrengthReduce;
    loop_address.run(program)?;

    let mut reduction_expand = reduction_expand::ReductionExpand;
    reduction_expand.run(program)?;

    let mut loop_unroll = loop_unroll::LoopUnroll;
    loop_unroll.run(program)?;

    run_after_loop_transforms(program)?;

    let mut load_materialize = load_materialize::MaterializeRepeatedLoads;
    load_materialize.run(program)?;

    let mut copy_prop = copy_prop::CopyProp;
    copy_prop.run(program)?;

    let mut inst_simplify = inst_simplify::InstSimplify;
    inst_simplify.run(program)?;

    let mut rem_abs = rem_abs::AbsRem2ToBitAnd;
    rem_abs.run(program)?;

    let mut rem_eq_zero = rem_eq_zero_to_bitand::RemEqZeroToBitAnd;
    rem_eq_zero.run(program)?;

    let mut bit_pack = bit_pack::BitPackSimplify;
    bit_pack.run(program)?;

    let mut bool_canonical = bool_canonical::BoolCfgCanonicalize;
    bool_canonical.run(program)?;

    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    let mut inst_simplify = inst_simplify::InstSimplify;
    inst_simplify.run(program)?;

    let mut copy_prop = copy_prop::CopyProp;
    copy_prop.run(program)?;

    let mut cse_local = cse_local::CseLocal;
    cse_local.run(program)?;

    let mut bool_branch = bool_branch::BoolBranchSimplify;
    bool_branch.run(program)?;

    let mut inst_simplify = inst_simplify::InstSimplify;
    inst_simplify.run(program)?;

    let mut copy_prop = copy_prop::CopyProp;
    copy_prop.run(program)?;

    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    let mut load_materialize = load_materialize::MaterializeRepeatedLoads;
    load_materialize.run(program)?;

    let mut copy_prop = copy_prop::CopyProp;
    copy_prop.run(program)?;

    let mut dead_temp = dead_temp::DeadTempElim;
    dead_temp.run(program)?;

    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    Ok(())
}

pub fn lower_large_zero_inits(program: &mut MirProgram) -> Result<(), CompileError> {
    let mut large_zero_init = zero_init_loop::LargeZeroInitLoop;
    large_zero_init.run(program)
}

fn run_after_loop_transforms(program: &mut MirProgram) -> Result<(), CompileError> {
    // Loop transforms duplicate MIR statements. Re-run scalar cleanup before
    // SSA/LIR so regalloc does not inherit stale copies.
    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    let mut inst_simplify = inst_simplify::InstSimplify;
    inst_simplify.run(program)?;

    let mut copy_prop = copy_prop::CopyProp;
    copy_prop.run(program)?;

    let mut cse_local = cse_local::CseLocal;
    cse_local.run(program)?;

    let mut dead_temp = dead_temp::DeadTempElim;
    dead_temp.run(program)?;

    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    Ok(())
}
