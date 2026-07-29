use crate::error::CompileError;
use crate::mir::MirProgram;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses, run_one_mir_pass};
use crate::mir::passes::framework::PassInfo;
use crate::mir::passes::{
    MirPass, cfg, const_fold, copy_prop, cse_local, dead_store, dead_temp, licm, load_store,
    loop_address, loop_branch_reduction_jam, loop_branchless_reduction,
    loop_carried_store_forwarding, loop_global, loop_pure_call_cse, loop_simple_unroll,
    loop_simplify, loop_stencil_interior_versioning, loop_tail_exit, loop_unroll_and_jam,
    scalar_canonicalization,
};

pub const MAX_SCALAR_CLEANUP_ROUNDS: usize = 8;

pub struct LoopOptimizerPipeline;
pub struct ScalarCleanupPipeline;

impl MirPass for LoopOptimizerPipeline {
    fn info(&self) -> PassInfo {
        PassInfo::new("loop-optimizer").with_legacy_names(&["loop-opt"])
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let group_name = self.info().name;
        run_child(program, ctx, group_name, &mut loop_simplify::LoopSimplify)?;
        run_child(
            program,
            ctx,
            group_name,
            &mut loop_global::LoopGlobalValueHoist,
        )?;
        run_child(program, ctx, group_name, &mut licm::LoopInvariantCodeMotion)?;
        run_child(program, ctx, group_name, &mut loop_tail_exit::LoopTailExit)?;

        let stencil_changed = run_child(
            program,
            ctx,
            group_name,
            &mut loop_stencil_interior_versioning::LoopStencilInteriorVersioning,
        )?;
        if stencil_changed {
            // PERF: Versioning exposes straight-line stores and loads. Pay for
            // alias/MemorySSA cleanup only when that transform changed MIR.
            run_child(program, ctx, group_name, &mut load_store::LoadStoreForward)?;
            run_child(program, ctx, group_name, &mut dead_store::DeadStoreElim)?;
        }

        let mut structured_changed = stencil_changed;
        structured_changed |= run_child(
            program,
            ctx,
            group_name,
            &mut loop_branch_reduction_jam::LoopBranchReductionJam,
        )?;
        structured_changed |= run_child(
            program,
            ctx,
            group_name,
            &mut loop_unroll_and_jam::LoopUnrollAndJam,
        )?;
        structured_changed |= run_child(
            program,
            ctx,
            group_name,
            &mut loop_branchless_reduction::LoopBranchlessReduction,
        )?;
        if structured_changed {
            run_scalar_cleanup(program, ctx, group_name)?;
            // PERF: Branch elimination and unrolling can create a dedicated
            // preheader or make an invariant must-execute. The old second
            // whole-group round found this through LoopSimplify + LICM; run
            // those two producers explicitly without repeating every loop
            // transform and memory analysis.
            run_child(program, ctx, group_name, &mut loop_simplify::LoopSimplify)?;
            run_child(program, ctx, group_name, &mut licm::LoopInvariantCodeMotion)?;
        }
        // PERF: Consume the canonical single-step induction before factor
        // unrolling duplicates its update. The unroller can then duplicate
        // the cheaper pointer recurrence without obscuring it from SCEV.
        let lowered = run_child(
            program,
            ctx,
            group_name,
            &mut loop_address::LoopStrengthReduce,
        )?;
        run_child(
            program,
            ctx,
            group_name,
            &mut loop_simple_unroll::SimpleLoopUnroll,
        )?;
        let carried = run_child(
            program,
            ctx,
            group_name,
            &mut loop_carried_store_forwarding::LoopCarriedStoreForwarding,
        )?;
        let reused_call = run_child(
            program,
            ctx,
            group_name,
            &mut loop_pure_call_cse::LoopPureCallCse,
        )?;
        if lowered || carried || reused_call {
            // PERF: These rewrites deliberately leave copy/address scaffolding;
            // a bounded scalar fixed point replaces the old second 22-pass
            // loop-optimizer round.
            run_scalar_cleanup(program, ctx, group_name)?;
        }
        Ok(PreservedAnalyses::All)
    }
}

impl MirPass for ScalarCleanupPipeline {
    fn info(&self) -> PassInfo {
        PassInfo::new("scalar-cleanup")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        run_scalar_cleanup(program, ctx, self.info().name)?;
        Ok(PreservedAnalyses::All)
    }
}

fn run_scalar_cleanup(
    program: &mut MirProgram,
    ctx: &mut MirPassContext,
    group_name: &str,
) -> Result<bool, CompileError> {
    let mut any_changed = false;
    for round in 0..MAX_SCALAR_CLEANUP_ROUNDS {
        let mut changed = false;
        changed |= run_child(program, ctx, group_name, &mut cfg::SimplifyCfg)?;
        changed |= run_child(program, ctx, group_name, &mut const_fold::ConstFold)?;
        changed |= run_child(
            program,
            ctx,
            group_name,
            &mut scalar_canonicalization::ScalarCanonicalization,
        )?;
        changed |= run_child(program, ctx, group_name, &mut copy_prop::CopyProp)?;
        changed |= run_child(program, ctx, group_name, &mut dead_temp::DeadTempElim)?;
        ctx.stats.inc(
            group_name,
            &format!("scalar-round{round}.changed"),
            changed as usize,
        );
        any_changed |= changed;
        if !changed {
            break;
        }
    }
    // Local CSE is a complete forward scan. Keep it outside the fixed point:
    // CSE can introduce a reuse copy that CopyProp immediately removes, so
    // treating either transient rewrite as convergence would oscillate.
    let cse_changed = run_child(program, ctx, group_name, &mut cse_local::CseLocal)?;
    if cse_changed {
        run_child(program, ctx, group_name, &mut copy_prop::CopyProp)?;
        run_child(program, ctx, group_name, &mut dead_temp::DeadTempElim)?;
    }
    Ok(any_changed || cse_changed)
}

fn run_child(
    program: &mut MirProgram,
    ctx: &mut MirPassContext,
    group_name: &str,
    pass: &mut dyn MirPass,
) -> Result<bool, CompileError> {
    let child_name = pass.info().name;
    let outcome = run_one_mir_pass(program, pass, ctx)?;
    if outcome.ran {
        ctx.stats.inc(
            group_name,
            &format!("child.{child_name}.changed"),
            outcome.changed as usize,
        );
    }
    Ok(outcome.changed)
}
