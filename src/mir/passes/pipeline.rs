use crate::mir::passes::{
    MirPass, bool_branch, bool_canonical, bounded_power_ladder, bounded_sroa, call_cse, cfg,
    const_fold, copy_prop, cse_local, dead_store, dead_temp, defer_zero_init, dominated_load_cse,
    function_dce, global_initializer_store_elim, if_to_switch, inline_const_return, inline_small,
    load_materialize, load_store, loop_bitwise_digit_reduction, loop_first_guard,
    loop_global_promotion, loop_group, loop_modular_recurrence, loop_overwrite,
    loop_repeat_overwrite, scalar_canonicalization, store_back, tail_recursion, update_store,
    zero_init_loop,
};

pub fn o1_pipeline() -> Vec<Box<dyn MirPass>> {
    let mut passes = Vec::new();
    passes.extend(canonicalization_prelude());
    passes.extend(ipo_cleanup());
    // FunctionDce establishes the closed set of source functions first.  Keep
    // this before address strength reduction so direct global writes have not
    // yet become pointer stores that the bounded proof intentionally rejects.
    passes.push(Box::new(
        global_initializer_store_elim::GlobalInitializerStoreElim,
    ));
    passes.extend(scalar_cleanup());
    // Inlining exposes a repeated region's complete overwrite and scalar
    // cleanup canonicalizes its loop domains.  Keep this before SROA/address
    // lowering so the proof still sees exact row-major objects and indices.
    // PERF: A constant-size preheader guard can remove all but the final
    // execution of a multi-trip, must-overwrite region without cloning it.
    passes.push(Box::new(loop_repeat_overwrite::LoopRepeatOverwriteElim));
    // Inlining exposes local aggregates, while scalar cleanup proves copied
    // indices constant. SROA needs both facts before it can stay constant-index
    // only and hand promotable elements to the following memory/SSA cleanup.
    passes.push(Box::new(bounded_sroa::BoundedSroa));
    passes.extend(memory_cleanup());
    passes.extend(loop_pipeline());
    passes.extend(late_cleanup());
    passes
}

fn canonicalization_prelude() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(cfg::SimplifyCfg),
        Box::new(defer_zero_init::DeferZeroInit),
        Box::new(cfg::SimplifyCfg),
        Box::new(zero_init_loop::LargeZeroInitLoop),
        Box::new(const_fold::ConstFold),
        Box::new(loop_overwrite::LoopOverwriteElim),
    ]
}

fn ipo_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        // PERF: Spend one linear MIR scan to remove identical pure calls before inlining clones
        // their bodies. PureCallCse's purity and argument-kill checks prove reuse; late CSE stays.
        Box::new(call_cse::PureCallCse),
        // PERF: Collapse complete power-of-two return ladders while they are
        // still visible as whole functions. Folding before InlineSmall avoids
        // cloning a dependent branch/jump-table CFG into every call site.
        Box::new(bounded_power_ladder::BoundedPowerLadderReduction),
        Box::new(inline_small::InlineSmall),
        Box::new(tail_recursion::TailRecursionElim),
        Box::new(inline_small::InlineSelfRecursiveOnce),
        Box::new(inline_small::InlineSmall),
        Box::new(function_dce::FunctionDce),
    ]
}

fn scalar_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(cfg::SimplifyCfg),
        Box::new(scalar_canonicalization::ScalarCanonicalization),
        Box::new(copy_prop::CopyProp),
        Box::new(cfg::SimplifyCfg),
        Box::new(const_fold::ConstFold),
        Box::new(cse_local::CseLocal),
        Box::new(call_cse::PureCallCse),
    ]
}

fn memory_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(load_store::LoadStoreForward),
        Box::new(update_store::ReuseUpdateStoreAddress),
        Box::new(dead_store::DeadStoreElim),
    ]
}

fn loop_pipeline() -> Vec<Box<dyn MirPass>> {
    // The loop optimizer owns loop-simplify and loop-local cleanup internally.
    // Keeping it as a single top-level pass preserves the current fixed-point
    // behavior while giving the O1 pipeline a named LLVM-style phase boundary.
    vec![
        Box::new(loop_group::LoopOptimizerPipeline),
        // PERF: The loop fixed point first exposes the exact branchless
        // two-block digit recurrence. Collapse it before later global
        // promotion loses the entry values that define the closed form.
        Box::new(loop_bitwise_digit_reduction::LoopBitwiseDigitReduction),
        // PERF: Closed-form loop replacement can shrink a previously
        // oversized helper below InlineSmall's existing bounded growth gates.
        // Remove its dead recurrence blocks before cloning, then expose the
        // complete caller memory region while global promotion can still keep
        // one scalar-global key live through the surrounding loop.
        Box::new(cfg::SimplifyCfg),
        Box::new(inline_small::InlineSmall),
        // PERF: Global promotion has a deliberate one-key-per-function pressure
        // cap. Running it once outside the loop fixed point prevents round two
        // from extending a second global live range through the same loop.
        Box::new(loop_global_promotion::LoopScalarGlobalPromotion),
        // Correlate a proven first-iteration guard only after the main loop
        // fixed point. The following late SimplifyCfg removes the dead guard.
        Box::new(loop_first_guard::LoopFirstGuardPeel),
        // PERF: Run after first-iteration peeling so wrapping a recursive call
        // cannot hide the direct-call loop shape from that transform. Only a
        // proven multi-trip, must-execute loop call receives entry guards.
        Box::new(inline_small::InlineRecursiveGuards),
    ]
}

fn late_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(cfg::SimplifyCfg),
        Box::new(inline_const_return::InlineConstReturn),
        // PERF: Loop and scalar cleanup can shrink a previously oversized
        // callee or caller below InlineSmall's existing growth limits. Revisit
        // the same legality checks here to remove newly profitable hot calls;
        // in particular, fixed digit-reduction helpers become single blocks.
        Box::new(inline_small::InlineSmall),
        Box::new(function_dce::FunctionDce),
        Box::new(cfg::SimplifyCfg),
        // Global scalar promotion temporarily leaves the old header bypassed.
        // This late CFG fold exposes the stable one-block recurrence consumed
        // here; running earlier would miss it in LoopInfo.
        Box::new(loop_modular_recurrence::LoopModularRecurrenceCollapse),
        // PERF: At this point loop/global cleanup has exposed repeated scalar
        // global reads across joins. Full MemorySSA stamps allow reuse through
        // non-clobbering branches without the unique-predecessor restriction.
        Box::new(dominated_load_cse::DominatedLoadCse),
        Box::new(load_materialize::MaterializeRepeatedLoads),
        Box::new(store_back::RedundantStoreBackElim),
        Box::new(copy_prop::CopyProp),
        Box::new(scalar_canonicalization::ScalarCanonicalization),
        Box::new(bool_canonical::BoolCfgCanonicalize),
        Box::new(cfg::SimplifyCfg),
        Box::new(scalar_canonicalization::ScalarCanonicalization),
        Box::new(copy_prop::CopyProp),
        Box::new(cse_local::CseLocal),
        Box::new(bool_branch::BoolBranchSimplify),
        Box::new(if_to_switch::IfToSwitch),
        Box::new(scalar_canonicalization::ScalarCanonicalization),
        Box::new(copy_prop::CopyProp),
        Box::new(cfg::SimplifyCfg),
        // CFG rewrites can create a new dominance relation; the pass remains
        // self-gating and materializes only a version with a dominated reuse.
        Box::new(dominated_load_cse::DominatedLoadCse),
        Box::new(load_materialize::MaterializeRepeatedLoads),
        Box::new(store_back::RedundantStoreBackElim),
        Box::new(copy_prop::CopyProp),
        Box::new(dead_temp::DeadTempElim),
        Box::new(cfg::SimplifyCfg),
    ]
}
