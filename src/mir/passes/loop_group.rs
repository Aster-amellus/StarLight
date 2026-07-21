use crate::error::CompileError;
use crate::mir::MirProgram;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses, run_one_mir_pass};
use crate::mir::passes::framework::PassInfo;
use crate::mir::passes::{
    MirPass, cfg, copy_prop, cse_local, dead_store, dead_temp, licm, load_store, loop_address,
    loop_branch_reduction_jam, loop_branchless_reduction, loop_carried_store_forwarding,
    loop_global, loop_invariant_load, loop_polyhedral_fusion, loop_polyhedral_interchange,
    loop_pure_call_cse, loop_simple_unroll, loop_simplify, loop_stencil_interior_versioning,
    loop_tail_exit, loop_unroll_and_jam, scalar_canonicalization, scalar_strength,
};

pub const MAX_LOOP_OPT_ROUNDS: usize = 2;

pub struct LoopOptimizerPipeline;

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
        let mut rounds = 0usize;
        for round in 0..MAX_LOOP_OPT_ROUNDS {
            rounds += 1;
            let mut changed = false;
            for mut child in loop_opt_children() {
                let child_name = child.info().name;
                let outcome = run_one_mir_pass(program, child.as_mut(), ctx)?;
                changed |= outcome.changed;
                if outcome.ran {
                    let counter = format!("child.{child_name}.changed");
                    ctx.stats
                        .inc(group_name, &counter, outcome.changed as usize);
                }
            }
            ctx.stats.inc(
                group_name,
                &format!("round{round}.changed"),
                changed as usize,
            );
            if !changed {
                break;
            }
        }
        ctx.stats.inc(group_name, "rounds", rounds);

        Ok(PreservedAnalyses::All)
    }
}

fn loop_opt_children() -> Vec<Box<dyn MirPass>> {
    vec![
        Box::new(loop_simplify::LoopSimplify),
        Box::new(loop_invariant_load::LoopInvariantLoadMaterialize),
        Box::new(loop_global::LoopGlobalValueHoist),
        Box::new(licm::LoopInvariantCodeMotion),
        Box::new(loop_tail_exit::LoopTailExit),
        // Preserve multidimensional Place structure through stencil legality
        // and strict SCoP discovery; the later loop-reduce child lowers it.
        Box::new(loop_stencil_interior_versioning::LoopStencilInteriorVersioning),
        // Fuse equal-domain producer/consumer SCoPs while array subscripts are
        // still explicit. CFG cleanup removes the bypassed sibling immediately.
        Box::new(loop_polyhedral_fusion::PolyhedralFusion),
        Box::new(cfg::SimplifyCfg),
        // PERF: fusion makes a producer store and consumer load adjacent. Run
        // the generic memory passes here, before loop-reduce turns equal array
        // places into separately named pointer recurrences.
        Box::new(load_store::LoadStoreForward),
        Box::new(dead_store::DeadStoreElim),
        // Exact SCoP discovery, complete dependence proof, and the first
        // rectangular schedule code generator run as one pass. Keeping the
        // detector out of the default path avoids repeating exact analysis.
        Box::new(loop_polyhedral_interchange::PolyhedralInterchange),
        Box::new(loop_branch_reduction_jam::LoopBranchReductionJam),
        Box::new(loop_unroll_and_jam::LoopUnrollAndJam),
        // PERF: The specialized lane transform gets first refusal. Generic
        // factor-two unrolling then exposes adjacent independent load/FPU work
        // while retaining an exact scalar tail for runtime bounds.
        Box::new(loop_simple_unroll::SimpleLoopUnroll),
        // Specialized lane transforms keep their original CFG first. The
        // branchless reduction then handles the remaining exact two-predicate
        // scalar shape before address lowering obscures source-level locals.
        Box::new(loop_branchless_reduction::LoopBranchlessReduction),
        Box::new(loop_address::LoopStrengthReduce),
        // PERF: loop-reduce exposes exact unit-stride pointer recurrences. Use
        // them before scalar cleanup rewrites the distance-one memory shape.
        Box::new(loop_carried_store_forwarding::LoopCarriedStoreForwarding),
        Box::new(scalar_strength::IndVarSimplify),
        Box::new(cfg::SimplifyCfg),
        Box::new(scalar_canonicalization::ScalarCanonicalization),
        Box::new(copy_prop::CopyProp),
        Box::new(cse_local::CseLocal),
        Box::new(dead_temp::DeadTempElim),
        // PERF: Guarded call reuse temporarily rotates the natural-loop
        // header. Run it after the round's scalar cleanup, then canonicalize
        // the CFG immediately so the next round sees the steady-state loop.
        Box::new(loop_pure_call_cse::LoopPureCallCse),
        Box::new(cfg::SimplifyCfg),
    ]
}
