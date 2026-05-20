use crate::mir::passes::{
    MirPass, bit_pack, bool_branch, bool_canonical, cfg, const_fold, copy_prop, cse_local,
    dead_store, dead_temp, defer_zero_init, digit_extract, function_dce, inline_small,
    inst_simplify, licm, load_materialize, load_store, loop_address, loop_unroll, reduction_expand,
    rem_abs, rem_eq_zero_to_bitand, sccp_lite, tail_recursion, update_store, zero_init_loop,
};

pub fn o1_pipeline() -> Vec<Box<dyn MirPass>> {
    let mut passes: Vec<Box<dyn MirPass>> = vec![
        Box::new(cfg::SimplifyCfg),
        Box::new(defer_zero_init::DeferZeroInit),
        Box::new(cfg::SimplifyCfg),
        Box::new(zero_init_loop::LargeZeroInitLoop),
        Box::new(const_fold::ConstFold),
        Box::new(digit_extract::DigitExtract),
        Box::new(cfg::SimplifyCfg),
        Box::new(inline_small::InlineSmall),
        Box::new(tail_recursion::TailRecursionElim),
        Box::new(inline_small::InlineSmall),
        Box::new(function_dce::FunctionDce),
        Box::new(cfg::SimplifyCfg),
        Box::new(inst_simplify::InstSimplify),
        Box::new(copy_prop::CopyProp),
        Box::new(sccp_lite::SccpLite),
        Box::new(cfg::SimplifyCfg),
        Box::new(const_fold::ConstFold),
        Box::new(cse_local::CseLocal),
        Box::new(load_store::LoadStoreForward),
        Box::new(update_store::ReuseUpdateStoreAddress),
        Box::new(dead_store::DeadStoreElim),
        Box::new(licm::LicmLite),
        Box::new(loop_address::LoopAddressStrengthReduce),
        Box::new(reduction_expand::ReductionExpand),
        Box::new(loop_unroll::LoopUnroll),
    ];
    passes.extend(after_loop_transform_cleanup());
    passes.extend([
        Box::new(load_materialize::MaterializeRepeatedLoads) as Box<dyn MirPass>,
        Box::new(copy_prop::CopyProp),
        Box::new(inst_simplify::InstSimplify),
        Box::new(rem_abs::AbsRem2ToBitAnd),
        Box::new(rem_eq_zero_to_bitand::RemEqZeroToBitAnd),
        Box::new(bit_pack::BitPackSimplify),
        Box::new(bool_canonical::BoolCfgCanonicalize),
        Box::new(cfg::SimplifyCfg),
        Box::new(inst_simplify::InstSimplify),
        Box::new(copy_prop::CopyProp),
        Box::new(cse_local::CseLocal),
        Box::new(bool_branch::BoolBranchSimplify),
        Box::new(inst_simplify::InstSimplify),
        Box::new(copy_prop::CopyProp),
        Box::new(cfg::SimplifyCfg),
        Box::new(load_materialize::MaterializeRepeatedLoads),
        Box::new(copy_prop::CopyProp),
        Box::new(dead_temp::DeadTempElim),
        Box::new(cfg::SimplifyCfg),
    ]);
    passes
}

fn after_loop_transform_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(cfg::SimplifyCfg),
        Box::new(inst_simplify::InstSimplify),
        Box::new(copy_prop::CopyProp),
        Box::new(cse_local::CseLocal),
        Box::new(dead_temp::DeadTempElim),
        Box::new(cfg::SimplifyCfg),
    ]
}
