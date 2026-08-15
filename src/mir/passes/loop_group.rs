use crate::error::CompileError;
use crate::mir::MirProgram;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses, run_one_mir_pass};
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::passes::{
    MirPass, cfg, const_fold, copy_prop, cse_local, dead_store, dead_temp, licm, load_store,
    loop_address, loop_branch_reduction_jam, loop_branchless_reduction,
    loop_carried_store_forwarding, loop_domain_partition, loop_global, loop_pure_call_cse,
    loop_simple_unroll, loop_simplify, loop_state_recurrence, loop_stencil_interior_versioning,
    loop_tail_exit, loop_unroll_and_jam, scalar_canonicalization,
};

pub const MAX_SCALAR_CLEANUP_ROUNDS: usize = 8;

pub struct LoopOptimizerPipeline;
pub struct VectorLoopOptimizerPipeline;
pub struct ScalarCleanupPipeline;

#[derive(Clone, Copy)]
enum AddressLoweringMode {
    LowerToCursors,
    PreserveIndexedPlacesForVectorLowering,
}

struct GroupRunner<'a> {
    program: &'a mut MirProgram,
    ctx: &'a mut MirPassContext,
    name: &'a str,
    changes: ChangeSet,
}

impl<'a> GroupRunner<'a> {
    fn new(program: &'a mut MirProgram, ctx: &'a mut MirPassContext, name: &'a str) -> Self {
        Self {
            program,
            ctx,
            name,
            changes: ChangeSet::none(),
        }
    }

    fn run(&mut self, pass: &mut dyn MirPass) -> Result<bool, CompileError> {
        let child_name = pass.info().name;
        let outcome = run_one_mir_pass(self.program, pass, self.ctx)?;
        self.changes = self.changes.union(outcome.change);
        if outcome.ran {
            self.ctx.stats.inc(
                self.name,
                &format!("child.{child_name}.changed"),
                outcome.changed() as usize,
            );
        }
        Ok(outcome.changed())
    }

    fn finish(self) -> ChangeSet {
        self.changes
    }
}

impl MirPass for LoopOptimizerPipeline {
    fn info(&self) -> PassInfo {
        PassInfo::new("loop-optimizer")
            .with_legacy_names(&["loop-opt"])
            .as_nested_pipeline()
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        run_loop_optimizer_pipeline(
            program,
            ctx,
            self.info().name,
            AddressLoweringMode::LowerToCursors,
        )
    }
}

impl MirPass for VectorLoopOptimizerPipeline {
    fn info(&self) -> PassInfo {
        PassInfo::new("loop-optimizer-vector-prep").as_nested_pipeline()
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        run_loop_optimizer_pipeline(
            program,
            ctx,
            self.info().name,
            AddressLoweringMode::PreserveIndexedPlacesForVectorLowering,
        )
    }
}

fn run_loop_optimizer_pipeline(
    program: &mut MirProgram,
    ctx: &mut MirPassContext,
    group_name: &'static str,
    address_mode: AddressLoweringMode,
) -> Result<PreservedAnalyses, CompileError> {
    let mut group = GroupRunner::new(program, ctx, group_name);
    group.run(&mut loop_simplify::LoopSimplify)?;
    group.run(&mut loop_global::LoopGlobalValueHoist)?;
    group.run(&mut licm::LoopInvariantCodeMotion)?;
    let linear_state_recurrence_changed =
        group.run(&mut loop_state_recurrence::LoopLinearStateRecurrence)?;
    if linear_state_recurrence_changed {
        // PERF: Linear summaries install a hidden power table and replace
        // the loop CFG. Rebuild analyses before the exact-memory strategy
        // so disjoint local and memory transitions can both be summarized.
        run_scalar_cleanup(&mut group)?;
        group.run(&mut loop_simplify::LoopSimplify)?;
    }
    let memory_state_recurrence_changed =
        group.run(&mut loop_state_recurrence::LoopMemoryStateRecurrence)?;
    if memory_state_recurrence_changed {
        // The summary peels one productive iteration and removes the old
        // backedge. Re-establish the scalar/loop boundary before later
        // structured transforms inspect the enclosing loop nest.
        run_scalar_cleanup(&mut group)?;
        group.run(&mut loop_simplify::LoopSimplify)?;
    }
    let tail_exit_changed = group.run(&mut loop_tail_exit::LoopTailExit)?;
    if tail_exit_changed {
        // PERF: A tail redirect can leave its dead comparison and bypass
        // blocks between the loop and address lowering. Clean only that
        // changed CFG so LoopStrengthReduce sees the stable recurrence;
        // unchanged functions pay no additional scalar fixed point.
        run_scalar_cleanup(&mut group)?;
    }

    let domain_changed = group.run(&mut loop_domain_partition::EarlyLoopDomainPartition)?;
    if domain_changed {
        // Value materialization runs before phase cloning in the same
        // analysis snapshot. Rebuild the scalar/loop boundary once after
        // their combined change.
        run_scalar_cleanup(&mut group)?;
        group.run(&mut loop_simplify::LoopSimplify)?;
    }

    let stencil_changed =
        group.run(&mut loop_stencil_interior_versioning::LoopStencilInteriorVersioning)?;
    if stencil_changed {
        // PERF: Versioning exposes straight-line stores and loads. Pay for
        // alias/MemorySSA cleanup only when that transform changed MIR.
        group.run(&mut load_store::LoadStoreForward)?;
        group.run(&mut dead_store::DeadStoreElim)?;
    }

    let mut structured_changed = stencil_changed;
    let branch_jam_changed = group.run(&mut loop_branch_reduction_jam::LoopBranchReductionJam)?;
    structured_changed |= branch_jam_changed;
    structured_changed |= group.run(&mut loop_unroll_and_jam::LoopUnrollAndJam)?;
    structured_changed |= group.run(&mut loop_branchless_reduction::LoopBranchlessReduction)?;
    let branch_lane_addresses_lowered =
        if branch_jam_changed && matches!(address_mode, AddressLoweringMode::LowerToCursors) {
            // PERF: Branch-jam lanes retain constant affine offsets only until
            // scalar cleanup rewrites them as derived induction temporaries.
            group.run(&mut loop_address::LoopStrengthReduce)?
        } else {
            if branch_jam_changed {
                group
                    .ctx
                    .stats
                    .inc(group.name, "loop-reduce.skipped.vector", 1);
            }
            false
        };
    if structured_changed {
        run_scalar_cleanup(&mut group)?;
        group.run(&mut loop_simplify::LoopSimplify)?;
        group.run(&mut licm::LoopInvariantCodeMotion)?;
    }
    let lowered = if matches!(address_mode, AddressLoweringMode::LowerToCursors) {
        group.run(&mut loop_address::LoopStrengthReduce)?
    } else {
        // PERF: RVV lowering needs canonical global indexed places so it can
        // prove unit-stride memory streams and materialize VL-dependent
        // addresses. The scalar cursor pass is still run by the default O1
        // pipeline; this variant is selected only by explicit vector
        // targets before vector legality analysis.
        group
            .ctx
            .stats
            .inc(group.name, "loop-reduce.skipped.vector", 1);
        false
    };
    let mut exact_unrolled = false;
    for round in 0..2 {
        let changed = group.run(&mut loop_simple_unroll::SimpleLoopUnroll)?;
        if !changed {
            break;
        }
        exact_unrolled = true;
        // PERF: Each pass invocation rewrites one exact loop per function.
        // Two bounded rounds expose a 2-D constant kernel without creating
        // a generic unroll fixed point or reviving runtime-trip expansion.
        run_scalar_cleanup(&mut group)?;
        if round == 0 {
            group.run(&mut loop_simplify::LoopSimplify)?;
        }
    }
    let carried = group.run(&mut loop_carried_store_forwarding::LoopCarriedStoreForwarding)?;
    let reused_call = group.run(&mut loop_pure_call_cse::LoopPureCallCse)?;
    if branch_lane_addresses_lowered || lowered || exact_unrolled || carried || reused_call {
        run_scalar_cleanup(&mut group)?;
    }
    Ok(group.finish().preserved())
}

impl MirPass for ScalarCleanupPipeline {
    fn info(&self) -> PassInfo {
        PassInfo::new("scalar-cleanup").as_nested_pipeline()
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut group = GroupRunner::new(program, ctx, self.info().name);
        run_scalar_cleanup(&mut group)?;
        Ok(group.finish().preserved())
    }
}

fn run_scalar_cleanup(group: &mut GroupRunner<'_>) -> Result<(), CompileError> {
    for round in 0..MAX_SCALAR_CLEANUP_ROUNDS {
        let mut changed = false;
        changed |= group.run(&mut cfg::SimplifyCfg)?;
        changed |= group.run(&mut const_fold::ConstFold)?;
        changed |= group.run(&mut scalar_canonicalization::ScalarCanonicalization)?;
        changed |= group.run(&mut copy_prop::CopyProp)?;
        changed |= group.run(&mut dead_temp::DeadTempElim)?;
        group.ctx.stats.inc(
            group.name,
            &format!("scalar-round{round}.changed"),
            changed as usize,
        );
        if !changed {
            break;
        }
    }
    // Local CSE is a complete forward scan. Keep it outside the fixed point:
    // CSE can introduce a reuse copy that CopyProp immediately removes, so
    // treating either transient rewrite as convergence would oscillate.
    let cse_changed = group.run(&mut cse_local::CseLocal)?;
    if cse_changed {
        group.run(&mut copy_prop::CopyProp)?;
        group.run(&mut dead_temp::DeadTempElim)?;
    }
    Ok(())
}
