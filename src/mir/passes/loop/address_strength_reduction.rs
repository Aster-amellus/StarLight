#[path = "address_strength_reduction/affine_index.rs"]
mod affine_index;
#[path = "address_strength_reduction/candidate.rs"]
mod candidate;
#[path = "address_strength_reduction/legality.rs"]
mod legality;
#[path = "address_strength_reduction/rewrite.rs"]
mod rewrite;
#[path = "address_strength_reduction/runtime_stride.rs"]
mod runtime_stride;

use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{Cfg, DominatorTree, NaturalLoop};
use crate::mir::core::liveness::peak_integer_pressure;
use crate::mir::core::loop_facts::{is_innermost_loop, loop_contains_call, loop_local_def_counts};
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{MirFunction, MirProgram};

pub struct LoopStrengthReduce;

const MAX_LOOP_ADDRESS_BLOCKS: usize = 8;
// PERF: GreedyRA exposes 25 allocatable integer registers. A paired cohort can
// add two loop-carried pointers; cap the projected MIR peak at 20 so address
// lowering and Machine combines retain five registers before final RA audit.
const MAX_PAIRED_COWALK_MIR_INTEGER_PRESSURE: usize = 20;

impl MirPass for LoopStrengthReduce {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("loop-reduce", "STARLIGHT_DISABLE_LOOP_REDUCE")
            .with_legacy_names(&["address-strength-reduction"])
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(self.info(), AnalysisUsage::loop_access()).run(
            program,
            ctx,
            |function, analyses, counters| {
                optimize_function_with_analyses(function, analyses, counters)
            },
        )
    }
}

fn optimize_function_with_analyses(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let cfg = analyses.cfg();
    let dom = analyses.dom();
    let loops = analyses.loops();
    let scev = analyses.scev();
    let loop_access = analyses.loop_access();
    let mut changed = false;
    for natural_loop in &loops.loops {
        counters.inc("loops_seen");
        counters.add(
            "loop_accesses_seen",
            loop_access.accesses(natural_loop.header).len(),
        );
        if !is_innermost_loop(loops, natural_loop) {
            counters.inc("rejected_non_innermost");
            continue;
        }
        changed |= optimize_loop(function, cfg, dom, scev, natural_loop, counters)?;
    }
    Ok(if changed {
        ChangeSet::cfg()
    } else {
        ChangeSet::none()
    })
}

fn optimize_loop(
    function: &mut MirFunction,
    cfg: &Cfg,
    dom: &DominatorTree,
    scev: &ScevAnalysis,
    natural_loop: &NaturalLoop,
    counters: &mut PassCounters,
) -> Result<bool, CompileError> {
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop) else {
        counters.inc("rejected_no_preheader");
        return Ok(false);
    };
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if natural_loop.blocks.len() > MAX_LOOP_ADDRESS_BLOCKS {
        counters.inc("rejected_large_loop");
        return Ok(false);
    }
    let reentry = legality::loop_exit_reentry(cfg, &loop_blocks, preheader);
    if reentry.reaches_loop_without_preheader {
        counters.inc("rejected_reentering_exit");
        return Ok(false);
    }
    if !legality::is_supported_latch(function, natural_loop) {
        counters.inc("rejected_latch");
        return Ok(false);
    }
    if loop_contains_call(function, &loop_blocks) {
        counters.inc("rejected_call");
        return Ok(false);
    }
    let def_counts = loop_local_def_counts(function, &loop_blocks)?;
    let inductions = candidate::loop_inductions(scev, natural_loop);
    if inductions.is_empty() {
        counters.inc("rejected_no_induction");
        return Ok(false);
    }

    let mut applied_any = false;
    for induction in inductions {
        let affine_defs = affine_index::affine_defs_for_induction(
            function,
            &loop_blocks,
            &def_counts,
            induction.local,
        )?;
        let invalid_keys = candidate::invalid_candidate_keys_after_induction_update(
            function,
            natural_loop,
            induction.local,
            &def_counts,
            &affine_defs,
        );
        counters.add("rejected_preupdated_induction", invalid_keys.len());
        let mut candidates = candidate::collect_candidates(
            function,
            natural_loop,
            induction.local,
            &def_counts,
            &affine_defs,
            &invalid_keys,
            if reentry.reaches_preheader { 2 } else { 1 },
        );
        let paired_candidates = candidates
            .iter()
            .filter(|candidate| candidate.admitted_as_paired_cowalk)
            .count();
        if paired_candidates > 0 {
            counters.inc("paired_nested_cowalk_pressure_checks");
            let existing_pressure = peak_integer_pressure(function, cfg, &loop_blocks);
            counters.add(
                "paired_nested_cowalk_existing_integer_pressure",
                existing_pressure,
            );
            if existing_pressure.saturating_add(paired_candidates)
                > MAX_PAIRED_COWALK_MIR_INTEGER_PRESSURE
            {
                candidates.retain(|candidate| !candidate.admitted_as_paired_cowalk);
                counters.add(
                    "paired_nested_cowalk_candidates_rejected_pressure",
                    paired_candidates,
                );
            }
        }
        counters.add(
            "single_use_cowalk_candidates",
            candidates
                .iter()
                .filter(|candidate| candidate::candidate_is_single_use_cowalk(candidate))
                .count(),
        );
        if candidates.is_empty() {
            counters.inc("rejected_no_candidates");
        } else {
            applied_any = true;
            // PERF: Loop reduction replaces affine address rebuilds with a
            // preheader pointer seed and latch increment. Candidate admission
            // requires repeated use, an independently profitable nested
            // strided stream, or a tightly bounded co-walking/fill cohort;
            // runtime-stride recurrences are handled by the separate pass
            // immediately below.
            let rewrite_stats = rewrite::apply(
                function,
                natural_loop,
                cfg,
                dom,
                rewrite::AddressStrengthReductionPlan {
                    preheader,
                    induction,
                    affine_defs,
                    def_counts: def_counts.clone(),
                    candidates,
                },
            )?;
            counters.add("candidates_applied", rewrite_stats.candidates_applied);
            counters.add("constant_prefix_cursors_coalesced", rewrite_stats.coalesced);
            counters.add(
                "mixed_cowalk_candidates_dropped",
                rewrite_stats.mixed_candidates_dropped,
            );
            counters.add(
                "mixed_cowalk_candidates_retained",
                rewrite_stats.mixed_candidates_retained,
            );
            counters.add(
                "paired_nested_cowalk_candidates_retained",
                rewrite_stats.paired_candidates_retained,
            );
            counters.add(
                "shadowed_cursor_candidates_pruned",
                rewrite_stats.shadowed_cursor_candidates_pruned,
            );
        }
        let runtime_stride_applied = runtime_stride::apply(
            function,
            natural_loop,
            preheader,
            induction.local,
            induction.step,
            &def_counts,
        )?;
        if runtime_stride_applied > 0 {
            counters.add("runtime_stride_candidates_applied", runtime_stride_applied);
            applied_any = true;
        }
    }
    Ok(applied_any)
}
