#[path = "address_strength_reduction/affine_index.rs"]
mod affine_index;
#[path = "address_strength_reduction/candidate.rs"]
mod candidate;
#[path = "address_strength_reduction/legality.rs"]
mod legality;
#[path = "address_strength_reduction/rewrite.rs"]
mod rewrite;

use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::alias::AliasFacts;
use crate::mir::analysis::range::RangeFacts;
use crate::mir::analysis::reaching_definition::ReachingDefinitionAnalysis;
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{Cfg, DominatorTree, NaturalLoop};
use crate::mir::core::expr::address_taken_plain_locals;
use crate::mir::core::liveness::{LocalLiveness, LoopTransformBudget};
use crate::mir::core::loop_facts::{
    LoopValueContract, is_innermost_loop, loop_contains_call, loop_local_def_counts,
};
use crate::mir::core::loop_shape::LoopSimplifyForm;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{MirFunction, MirProgram};

use self::candidate::CursorAdmission;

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
        usage.reaching = true;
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
    let reaching = analyses.reaching.as_ref().ok_or_else(|| {
        CompileError::new("internal error: loop reduction requires reaching definitions")
    })?;
    let range = analyses.range.as_ref().ok_or_else(|| {
        CompileError::new("internal error: loop reduction requires range analysis")
    })?;
    let mut changed = false;
    let mut runtime_stride_used_in_function = false;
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
                reaching,
                scev,
                natural_loop,
                counters,
                &mut runtime_stride_used_in_function,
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
    reaching: &ReachingDefinitionAnalysis,
    scev: &ScevAnalysis,
    natural_loop: &NaturalLoop,
    counters: &mut PassCounters,
    runtime_stride_used_in_function: &mut bool,
) -> Result<bool, CompileError> {
    let Some(form) = LoopSimplifyForm::analyze(function, cfg, natural_loop) else {
        counters.inc("rejected_no_preheader");
        return Ok(false);
    };
    let preheader = form.preheader();
    let loop_region = form.region();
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
            dom,
        )?;
        let address_unstable = address_taken_plain_locals(function);
        let mut invalid_keys = candidate::invalid_candidate_keys_after_induction_update(
            function,
            natural_loop,
            reaching,
            induction.local,
            &def_counts,
            &affine_defs,
            &address_unstable,
        );
        counters.add("rejected_preupdated_induction", invalid_keys.len());
        let min_use_count = if reentry.reaches_preheader { 2 } else { 1 };
        let allow_reentered_streaming_store = has_unique_induction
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
            );
        let provisional_candidates = candidate::collect_candidates(
            function,
            natural_loop,
            induction.local,
            &def_counts,
            &affine_defs,
            &address_unstable,
            &invalid_keys,
            min_use_count,
            allow_reentered_streaming_store,
        );
        let wrapping_targets = provisional_candidates
            .iter()
            .filter(|candidate| {
                !candidate::candidate_index_arithmetic_is_no_wrap(
                    function,
                    natural_loop,
                    preheader,
                    dom,
                    range,
                    induction.local,
                    &def_counts,
                    &affine_defs,
                    &address_unstable,
                    candidate,
                )
            })
            .map(|candidate| candidate.target.clone())
            .collect::<Vec<_>>();
        counters.add("rejected_wrapping_index", wrapping_targets.len());
        invalid_keys.extend(wrapping_targets);
        let mut candidates = candidate::collect_candidates(
            function,
            natural_loop,
            induction.local,
            &def_counts,
            &affine_defs,
            &address_unstable,
            &invalid_keys,
            min_use_count,
            allow_reentered_streaming_store,
        );
        if candidates.iter().any(|candidate| {
            candidate.admission == CursorAdmission::GroupedCowalk
                && candidate.address_result.is_some()
        }) {
            let values = LoopValueContract::analyze(function, cfg, &form)?;
            let mut rejected_boundary_reuse = 0;
            for candidate in &mut candidates {
                let Some(address_result) = candidate.address_result else {
                    continue;
                };
                if !values.is_rewrite_private(address_result) {
                    candidate.address_result = None;
                    rejected_boundary_reuse += 1;
                }
            }
            counters.add(
                "grouped_address_result_reuse_rejected_boundary",
                rejected_boundary_reuse,
            );
        }
        let mixed_candidates = candidates
            .iter()
            .filter(|candidate| candidate.admission == CursorAdmission::MixedCowalk)
            .count();
        let grouped_candidates = candidates
            .iter()
            .filter(|candidate| candidate.admission == CursorAdmission::GroupedCowalk)
            .count();
        let streaming_store_candidates_considered = candidates
            .iter()
            .filter(|candidate| candidate.admission == CursorAdmission::StreamingStore)
            .count();
        if streaming_store_candidates_considered > 0 {
            counters.add(
                "streaming_store_candidates_considered",
                streaming_store_candidates_considered,
            );
            let before = candidates.len();
            candidates.retain(|candidate| {
                candidate.admission != CursorAdmission::StreamingStore
                    || candidate::candidate_must_execute(
                        function,
                        natural_loop,
                        dom,
                        induction.local,
                        &def_counts,
                        &affine_defs,
                        &address_unstable,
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
            .filter(|candidate| candidate.admission == CursorAdmission::StreamingStore)
            .count();
        if mixed_candidates > 1 || grouped_candidates > 0 || streaming_store_candidates > 0 {
            let optional_cursor_count = candidates
                .iter()
                .filter(|candidate| candidate.admission != CursorAdmission::Independent)
                .count();
            let reused_results = candidates
                .iter()
                .filter_map(|candidate| {
                    (candidate.admission == CursorAdmission::GroupedCowalk)
                        .then_some(candidate.address_result)
                        .flatten()
                })
                .collect::<HashSet<_>>();
            let new_cursor_count = optional_cursor_count.saturating_sub(reused_results.len());
            // PERF: A grouped cursor can carry a closed AddressOf result in
            // that same local. Project those existing locals as loop-live so
            // overlap at the true peak is counted once; only synthetic cursor
            // locals are additive. This retains the five-register backend
            // reserve without double-charging interleaved lane addresses.
            let existing_pressure = LocalLiveness::new(function, cfg)
                .peak_in_blocks_with_forced_live(function, &loop_blocks, &reused_results);
            counters.inc("optional_cursor_pressure_checks");
            counters.add(
                "optional_cursor_existing_integer_pressure",
                existing_pressure.integer,
            );
            counters.add(
                "optional_cursor_reused_results_projected",
                reused_results.len(),
            );
            counters.add("optional_cursor_new_live_ranges", new_cursor_count);
            if !LoopTransformBudget::integer(new_cursor_count).admits(existing_pressure) {
                candidates.retain(|candidate| candidate.admission == CursorAdmission::Independent);
                counters.add(
                    "optional_cursor_candidates_rejected_pressure",
                    optional_cursor_count,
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
            // runtime-stride recurrences are collected after refreshing facts
            // from this rewrite.
            let rewrite_stats = rewrite::apply(
                function,
                natural_loop,
                cfg,
                dom,
                range,
                reaching,
                rewrite::AddressStrengthReductionPlan {
                    preheader,
                    induction,
                    affine_defs,
                    def_counts: def_counts.clone(),
                    address_unstable: address_unstable.clone(),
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
                rewrite_stats.grouped_candidates_retained,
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
        let runtime_cfg = Cfg::new(function);
        let runtime_alias = AliasFacts::new(function);
        let runtime_reaching =
            ReachingDefinitionAnalysis::new(function, &runtime_cfg, &runtime_alias);
        let runtime_range = RangeFacts::new(function);
        let mut runtime_stride_streams = candidate::runtime_stride_streams(
            function,
            natural_loop,
            preheader,
            dom,
            &runtime_range,
            &runtime_reaching,
            induction.local,
            induction.step,
            &runtime_stride_def_counts,
            &address_unstable,
        )?;
        if *runtime_stride_used_in_function && !runtime_stride_streams.is_empty() {
            // PERF: A runtime-stride cursor removes hot index/address work but
            // extends one pointer across the loop. Final RV64GC comparison of
            // the frozen pressure sample showed the second cursor in one
            // function adding a spill/reload pair, so keep at most one until
            // backend liveness can prove the combined live-range pressure.
            counters.add(
                "runtime_stride_candidates_rejected_function_budget",
                runtime_stride_streams.len(),
            );
            runtime_stride_streams.clear();
        }
        let runtime_stride_applied = rewrite::apply_runtime_stride(
            function,
            natural_loop,
            preheader,
            induction.local,
            runtime_stride_streams,
        )?;
        if runtime_stride_applied > 0 {
            counters.add("runtime_stride_candidates_applied", runtime_stride_applied);
            *runtime_stride_used_in_function = true;
            applied_any = true;
        }
    }
    Ok(applied_any)
}
