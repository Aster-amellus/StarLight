use crate::mir::passes::{
    MirPass, bounded_power_ladder, call_cse, cfg, const_fold, dead_store, defer_zero_init,
    dominated_load_cse, function_dce, global_initializer_store_elim, inline_small, load_store,
    loop_bitwise_digit_reduction, loop_domain_partition, loop_group, loop_overwrite,
    loop_repeat_overwrite, loop_simplify, region_scalar_promotion, structural_recursion,
    tail_recursion, update_store, zero_init_loop,
};

pub fn o1_pipeline() -> Vec<Box<dyn MirPass>> {
    o1_pipeline_with(LoopPipelineMode::Scalar)
}

pub fn o1_vector_pipeline() -> Vec<Box<dyn MirPass>> {
    o1_pipeline_with(LoopPipelineMode::VectorPreparation)
}

#[derive(Clone, Copy)]
enum LoopPipelineMode {
    Scalar,
    VectorPreparation,
}

fn o1_pipeline_with(mode: LoopPipelineMode) -> Vec<Box<dyn MirPass>> {
    let mut passes = Vec::new();
    passes.extend(canonicalization_prelude());
    passes.extend(ipo_cleanup());
    // FunctionDce establishes the closed set of source functions first.  Keep
    // this before address strength reduction so direct global writes have not
    // yet become pointer stores that the bounded proof intentionally rejects.
    passes.push(Box::new(
        global_initializer_store_elim::GlobalInitializerStoreElim,
    ));
    passes.push(Box::new(loop_group::ScalarCleanupPipeline));
    // Inlining exposes a repeated region's complete overwrite and scalar
    // cleanup canonicalizes its loop domains.  Keep this before SROA/address
    // lowering so the proof still sees exact row-major objects and indices.
    // PERF: A constant-size preheader guard can remove all but the final
    // execution of a multi-trip, must-overwrite region without cloning it.
    passes.push(Box::new(loop_repeat_overwrite::LoopRepeatOverwriteElim));
    passes.extend(memory_cleanup());
    passes.extend(loop_pipeline(mode));
    passes.extend(late_cleanup());
    passes
}

fn canonicalization_prelude() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(cfg::SimplifyCfg),
        Box::new(defer_zero_init::DeferZeroInit),
        Box::new(zero_init_loop::LargeZeroInitLoop),
        Box::new(const_fold::ConstFold),
        Box::new(loop_simplify::LoopSimplify),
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
        Box::new(structural_recursion::StructuralRecursionElim),
        Box::new(inline_small::InlineSelfRecursiveOnce),
        Box::new(inline_small::InlineSmall),
        Box::new(call_cse::PureCallCse),
        Box::new(function_dce::FunctionDce),
    ]
}

fn memory_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(load_store::LoadStoreForward),
        Box::new(update_store::ReuseUpdateStoreAddress),
        Box::new(dead_store::DeadStoreElim),
    ]
}

fn loop_pipeline(mode: LoopPipelineMode) -> Vec<Box<dyn MirPass>> {
    // The loop optimizer owns loop-simplify and loop-local cleanup internally.
    // Keeping it as a single top-level pass preserves the current fixed-point
    // behavior while giving the O1 pipeline a named LLVM-style phase boundary.
    let loop_optimizer: Box<dyn MirPass> = match mode {
        LoopPipelineMode::Scalar => Box::new(loop_group::LoopOptimizerPipeline),
        LoopPipelineMode::VectorPreparation => Box::new(loop_group::VectorLoopOptimizerPipeline),
    };
    vec![
        loop_optimizer,
        // PERF: The loop fixed point first exposes the exact branchless
        // two-block digit recurrence while its entry values still define the
        // closed form.
        Box::new(loop_bitwise_digit_reduction::LoopBitwiseDigitReduction),
        // PERF: Closed-form loop replacement can shrink a previously
        // oversized helper below InlineSmall's existing bounded growth gates.
        // Remove its dead recurrence blocks before cloning, then expose the
        // complete caller CFG for the remaining loop consumers.
        Box::new(cfg::SimplifyCfg),
        Box::new(inline_small::InlineSmall),
        // Late inlining can expose new loops after the loop optimizer's
        // internal canonicalization. Recursive guard inlining consumes exact
        // counted control, so re-establish the structural contract first.
        Box::new(loop_simplify::LoopSimplify),
        // Only a proven multi-trip, must-execute loop call receives entry guards.
        Box::new(inline_small::InlineRecursiveGuards),
        // PERF: Peel a bounded first phase only after recursive base guards
        // exist, so the cloned first call retains the same call-bypass logic.
        Box::new(loop_domain_partition::LateLoopDomainPartition),
    ]
}

fn late_cleanup() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(cfg::SimplifyCfg),
        // PERF: Loop and scalar cleanup can shrink a previously oversized
        // callee or caller below InlineSmall's existing growth limits. Revisit
        // the same legality checks here to remove newly profitable hot calls;
        // in particular, fixed digit-reduction helpers become single blocks.
        Box::new(inline_small::InlineSmall),
        Box::new(function_dce::FunctionDce),
        // Scalar cleanup begins with SimplifyCfg, so it also consumes CFG
        // changes exposed by late inlining.
        Box::new(loop_group::ScalarCleanupPipeline),
        // Loop summaries consume exact global recurrences before promotion
        // turns the remaining closed scalar state into locals.
        Box::new(region_scalar_promotion::RegionScalarPromotion),
        // PERF: Loop lowering and scalar cleanup make equivalent dynamic
        // addresses syntactically identical. Revisit load/store forwarding
        // here to remove exact store-backs before final memory CSE.
        Box::new(load_store::LoadStoreForward),
        // PERF: Late CFG and scalar cleanup establish the final dominance
        // relation. Build MemorySSA only once here.
        Box::new(dominated_load_cse::DominatedLoadCse),
        Box::new(loop_group::ScalarCleanupPipeline),
        // SSA construction requires dedicated exits to materialize loop-exit
        // phis. Late CFG cleanup may merge those bridges, so re-establish the
        // structural contract after the final loop-affecting cleanup.
        Box::new(loop_simplify::LoopSimplify),
        // PERF: Clone monotone phases only after memory forwarding and CSE;
        // otherwise every clone makes those superlinear analyses repeat work.
        Box::new(loop_domain_partition::FinalLoopDomainPhasePartition),
        // Preserve the stable top-level SSA boundary even when the nested
        // partition pipeline reaches its round cap immediately after a split.
        Box::new(loop_simplify::LoopSimplify),
    ]
}
