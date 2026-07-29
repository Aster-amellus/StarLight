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

use crate::error::CompileError;
use crate::mir::analysis::range::RangeFacts;
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{Cfg, DominatorTree, NaturalLoop};
use crate::mir::core::liveness::peak_integer_pressure;
use crate::mir::core::loop_facts::{
    LoopRegion, is_innermost_loop, loop_contains_call, loop_local_def_counts,
};
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{MirFunction, MirProgram};

pub struct LoopStrengthReduce;

// PERF: Predicated unroll-and-jam schedules can have several tiny decision
// blocks while still carrying only a bounded set of affine streams. The
// candidate and rewrite stages already cap retained cursors at four, so admit
// the supported four-lane schedule without making analysis cost unbounded.
const MAX_LOOP_ADDRESS_BLOCKS: usize = 16;
// PERF: GreedyRA exposes 25 allocatable integer registers. Optional cursor
// cohorts add one or two loop-carried pointers; cap the projected MIR peak at
// 20 so address lowering and Machine combines retain five registers before the
// final RA audit.
const MAX_OPTIONAL_CURSOR_MIR_INTEGER_PRESSURE: usize = 20;

impl MirPass for LoopStrengthReduce {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("loop-reduce", "STARLIGHT_DISABLE_LOOP_REDUCE").with_legacy_names(&[
            "address-strength-reduction",
            "indvars",
            "scalar-strength-reduction",
        ])
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut usage = AnalysisUsage::scev_loops();
        usage.range = true;
        FunctionPassDriver::new(self.info(), usage).run(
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
    let range = analyses.range.as_ref().ok_or_else(|| {
        CompileError::new("internal error: loop reduction requires range analysis")
    })?;
    let mut changed = false;
    for natural_loop in &loops.loops {
        counters.inc("loops_seen");
        if !is_innermost_loop(loops, natural_loop) {
            counters.inc("rejected_non_innermost");
        } else {
            changed |= optimize_loop(
                function,
                cfg,
                dom,
                range,
                scev,
                natural_loop,
                natural_loop.unique_latch().is_some(),
                counters,
            )?;
        }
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
    range: &RangeFacts,
    scev: &ScevAnalysis,
    natural_loop: &NaturalLoop,
    has_unique_loop_header: bool,
    counters: &mut PassCounters,
) -> Result<bool, CompileError> {
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop) else {
        counters.inc("rejected_no_preheader");
        return Ok(false);
    };
    let loop_region = LoopRegion::from_natural_loop(function, cfg, natural_loop)
        .ok_or_else(|| CompileError::new("internal error: invalid strength-reduction loop"))?;
    let loop_blocks = loop_region.blocks();
    if natural_loop.blocks.len() > MAX_LOOP_ADDRESS_BLOCKS {
        counters.inc("rejected_large_loop");
        return Ok(false);
    }
    let reentry = loop_region.exit_reentry(cfg, preheader);
    if reentry.reaches_loop_without_preheader {
        counters.inc("rejected_reentering_exit");
        return Ok(false);
    }
    if !legality::is_supported_latch(function, natural_loop) {
        counters.inc("rejected_latch");
        return Ok(false);
    }
    if loop_contains_call(function, loop_blocks) {
        counters.inc("rejected_call");
        return Ok(false);
    }
    let inductions = candidate::loop_inductions(scev, natural_loop);
    if inductions.is_empty() {
        counters.inc("rejected_no_induction");
        return Ok(false);
    }
    let has_unique_induction = inductions.len() == 1;

    let mut applied_any = false;
    for induction in inductions {
        // Candidate rewrites add loop-carried pointer definitions. Recompute
        // this scalar fact for every induction so a later dimension cannot
        // treat a cursor created earlier in this invocation as invariant.
        let def_counts = loop_local_def_counts(function, loop_blocks)?;
        let affine_defs = affine_index::affine_defs_for_induction(
            function,
            loop_blocks,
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
            has_unique_loop_header
                && has_unique_induction
                && reentry.reaches_preheader
                && induction.step == 1
                && legality::proves_minimum_unit_trip_count(
                    function,
                    cfg,
                    range,
                    scev,
                    natural_loop,
                    preheader,
                    induction.local,
                    3,
                ),
        );
        let mixed_candidates = candidates
            .iter()
            .filter(|candidate| candidate.admitted_as_mixed_cowalk)
            .count();
        if mixed_candidates > 1 {
            counters.inc("mixed_cowalk_pressure_checks");
            let existing_pressure = peak_integer_pressure(function, cfg, &loop_blocks);
            counters.add("mixed_cowalk_existing_integer_pressure", existing_pressure);
            if existing_pressure.saturating_add(mixed_candidates)
                > MAX_OPTIONAL_CURSOR_MIR_INTEGER_PRESSURE
            {
                candidates.retain(|candidate| !candidate.admitted_as_mixed_cowalk);
                counters.add(
                    "mixed_cowalk_candidates_rejected_pressure",
                    mixed_candidates,
                );
            }
        }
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
                > MAX_OPTIONAL_CURSOR_MIR_INTEGER_PRESSURE
            {
                candidates.retain(|candidate| !candidate.admitted_as_paired_cowalk);
                counters.add(
                    "paired_nested_cowalk_candidates_rejected_pressure",
                    paired_candidates,
                );
            }
        }
        let streaming_store_candidates_considered = candidates
            .iter()
            .filter(|candidate| candidate.admitted_as_streaming_store)
            .count();
        if streaming_store_candidates_considered > 0 {
            counters.add(
                "streaming_store_candidates_considered",
                streaming_store_candidates_considered,
            );
            let before = candidates.len();
            candidates.retain(|candidate| {
                !candidate.admitted_as_streaming_store
                    || candidate::candidate_must_execute(
                        function,
                        natural_loop,
                        dom,
                        induction.local,
                        &def_counts,
                        &affine_defs,
                        candidate,
                    )
            });
            counters.add(
                "streaming_store_candidates_rejected_control",
                before.saturating_sub(candidates.len()),
            );
        }
        let streaming_store_candidates = candidates
            .iter()
            .filter(|candidate| candidate.admitted_as_streaming_store)
            .count();
        if streaming_store_candidates > 0 {
            counters.inc("streaming_store_pressure_checks");
            let existing_pressure = peak_integer_pressure(function, cfg, &loop_blocks);
            counters.add(
                "streaming_store_existing_integer_pressure",
                existing_pressure,
            );
            if existing_pressure.saturating_add(streaming_store_candidates)
                > MAX_OPTIONAL_CURSOR_MIR_INTEGER_PRESSURE
            {
                candidates.retain(|candidate| !candidate.admitted_as_streaming_store);
                counters.add(
                    "streaming_store_candidates_rejected_pressure",
                    streaming_store_candidates,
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
                "streaming_store_candidates_retained",
                rewrite_stats.streaming_store_candidates_retained,
            );
            counters.add(
                "shadowed_cursor_candidates_pruned",
                rewrite_stats.shadowed_cursor_candidates_pruned,
            );
        }
        // `rewrite::apply` may have inserted a loop-carried cursor above. The
        // runtime-stride recognizer must consume facts from the current MIR,
        // not the snapshot that preceded that rewrite.
        let runtime_stride_def_counts = loop_local_def_counts(function, &loop_blocks)?;
        let runtime_stride_applied = runtime_stride::apply(
            function,
            natural_loop,
            preheader,
            induction.local,
            induction.step,
            &runtime_stride_def_counts,
        )?;
        if runtime_stride_applied > 0 {
            counters.add("runtime_stride_candidates_applied", runtime_stride_applied);
            applied_any = true;
        }
    }
    Ok(applied_any)
}
