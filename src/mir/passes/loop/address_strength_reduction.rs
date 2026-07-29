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

use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::range::RangeFacts;
use crate::mir::analysis::scev::{ScevAddRec, ScevAnalysis};
use crate::mir::analysis::{Cfg, DominatorTree, NaturalLoop};
use crate::mir::core::expr::operand_const_i32;
use crate::mir::core::liveness::peak_integer_pressure;
use crate::mir::core::loop_facts::{
    LoopRegion, is_innermost_loop, loop_contains_call, loop_local_def_counts,
};
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::visit::{statement_reads_local, terminator_reads_local};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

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
        let mut usage = AnalysisUsage::loop_access();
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
    let loop_access = analyses.loop_access();
    let range = analyses.range.as_ref().ok_or_else(|| {
        CompileError::new("internal error: loop reduction requires range analysis")
    })?;
    let mut changed = false;
    for natural_loop in &loops.loops {
        counters.inc("loops_seen");
        counters.add(
            "loop_accesses_seen",
            loop_access.accesses(natural_loop.header).len(),
        );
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
        if std::env::var_os("STARLIGHT_DISABLE_INDVARS").is_none() {
            changed |= reduce_scalar_multiplications(function, cfg, scev, natural_loop, counters)?;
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

#[derive(Debug)]
struct ScalarRecurrenceCandidate {
    block: BasicBlockId,
    statement: usize,
    destination: LocalId,
    initial: Rvalue,
    delta: i32,
}

fn reduce_scalar_multiplications(
    function: &mut MirFunction,
    cfg: &Cfg,
    scev: &ScevAnalysis,
    natural_loop: &NaturalLoop,
    counters: &mut PassCounters,
) -> Result<bool, CompileError> {
    let Some(latch) = natural_loop.unique_latch() else {
        counters.inc("scalar_rejected_no_latch");
        return Ok(false);
    };
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop) else {
        counters.inc("scalar_rejected_no_preheader");
        return Ok(false);
    };
    let loop_region = LoopRegion::from_natural_loop(function, cfg, natural_loop)
        .ok_or_else(|| CompileError::new("internal error: invalid scalar-strength loop"))?;
    let loop_blocks = loop_region.blocks();
    if loop_region
        .exit_reentry(cfg, preheader)
        .reaches_loop_without_preheader
    {
        counters.inc("scalar_rejected_reentry");
        return Ok(false);
    }
    if loop_contains_call(function, loop_blocks) {
        counters.inc("scalar_rejected_call");
        return Ok(false);
    }

    let def_counts = loop_local_def_counts(function, loop_blocks)?;
    let add_recs = scev
        .loop_add_recs(natural_loop.header, latch)
        .cloned()
        .collect::<Vec<_>>();
    let mut candidates = Vec::new();
    for add_rec in &add_recs {
        collect_scalar_recurrences(
            function,
            natural_loop,
            loop_blocks,
            &def_counts,
            add_rec,
            &mut candidates,
        );
    }
    if candidates.is_empty() {
        counters.inc("scalar_rejected_no_candidate");
        return Ok(false);
    }

    // PERF: Replacing one loop-body multiply with a preheader multiply and a
    // latch add saves one RV64 multiply latency per completed iteration. The
    // recurrence is admitted only when its temporary has one loop definition
    // and every use follows that definition in the same block, so it adds one
    // live scalar without creating a loop phi or cross-block lifetime.
    apply_scalar_recurrences(function, preheader, latch, &candidates)?;
    counters.add("scalar_candidates_applied", candidates.len());
    Ok(true)
}

fn collect_scalar_recurrences(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    def_counts: &HashMap<LocalId, usize>,
    add_rec: &ScevAddRec,
    out: &mut Vec<ScalarRecurrenceCandidate>,
) {
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let Some((destination, scale, initial)) =
                scalar_mul_candidate(function, statement, def_counts, add_rec.local)
            else {
                continue;
            };
            if block
                .statements
                .iter()
                .take(statement_index)
                .any(|statement| {
                    matches!(
                        statement,
                        Statement::Assign {
                            place: Place::Local(local),
                            ..
                        } | Statement::ZeroInit {
                            place: Place::Local(local),
                            ..
                        } if *local == add_rec.local
                    )
                })
                || !uses_follow_definition(
                    function,
                    loop_blocks,
                    *block_id,
                    statement_index,
                    destination,
                )
            {
                continue;
            }
            out.push(ScalarRecurrenceCandidate {
                block: *block_id,
                statement: statement_index,
                destination,
                initial,
                delta: add_rec.step.wrapping_mul(scale),
            });
        }
    }
}

fn scalar_mul_candidate(
    function: &MirFunction,
    statement: &Statement,
    def_counts: &HashMap<LocalId, usize>,
    induction: LocalId,
) -> Option<(LocalId, i32, Rvalue)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            initial @ Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    let local = function.locals.get(*destination)?;
    if local.kind != LocalKind::Temp
        || local.ty != MirType::I32
        || local.object.is_some()
        || def_counts.get(destination).copied() != Some(1)
    {
        return None;
    }
    let scale = match (
        operand_is_local(lhs, induction),
        operand_is_local(rhs, induction),
    ) {
        (true, false) => operand_const_i32(rhs)?,
        (false, true) => operand_const_i32(lhs)?,
        _ => return None,
    };
    (!matches!(scale, 0 | 1)).then_some((*destination, scale, initial.clone()))
}

fn uses_follow_definition(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    candidate_block: BasicBlockId,
    candidate_statement: usize,
    local: LocalId,
) -> bool {
    let mut uses = 0usize;
    for (block_id, block) in function.blocks.iter() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            if statement_reads_local(statement, local) {
                if !loop_blocks.contains(&block_id)
                    || block_id != candidate_block
                    || statement_index <= candidate_statement
                {
                    return false;
                }
                uses += 1;
            }
        }
        if terminator_reads_local(&block.terminator, local) {
            if !loop_blocks.contains(&block_id) || block_id != candidate_block {
                return false;
            }
            uses += 1;
        }
    }
    uses != 0
}

fn apply_scalar_recurrences(
    function: &mut MirFunction,
    preheader: BasicBlockId,
    latch: BasicBlockId,
    candidates: &[ScalarRecurrenceCandidate],
) -> Result<(), CompileError> {
    let recurrences = candidates
        .iter()
        .map(|_| {
            function.locals.push(LocalDecl {
                name: Some("mul.rec".to_string()),
                ty: MirType::I32,
                object: None,
                kind: LocalKind::Temp,
            })
        })
        .collect::<Vec<_>>();
    let preheader = function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid loop preheader"))?;
    preheader
        .statements
        .extend(
            candidates
                .iter()
                .zip(&recurrences)
                .map(|(candidate, recurrence)| Statement::Assign {
                    place: Place::Local(*recurrence),
                    rvalue: candidate.initial.clone(),
                }),
        );

    let mut removals = HashMap::<BasicBlockId, Vec<usize>>::new();
    for (candidate, recurrence) in candidates.iter().zip(&recurrences) {
        let block = function
            .blocks
            .get_mut(candidate.block)
            .ok_or_else(|| CompileError::new("internal error: invalid scalar recurrence block"))?;
        for statement in block.statements.iter_mut().skip(candidate.statement + 1) {
            replace_statement_use(statement, candidate.destination, *recurrence);
        }
        replace_terminator_use(&mut block.terminator, candidate.destination, *recurrence);
        removals
            .entry(candidate.block)
            .or_default()
            .push(candidate.statement);
    }
    for (block_id, mut indices) in removals {
        let block = function
            .blocks
            .get_mut(block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid scalar recurrence block"))?;
        indices.sort_unstable_by(|left, right| right.cmp(left));
        for index in indices {
            block.statements.remove(index);
        }
    }

    let latch = function
        .blocks
        .get_mut(latch)
        .ok_or_else(|| CompileError::new("internal error: invalid loop latch"))?;
    latch
        .statements
        .extend(
            candidates
                .iter()
                .zip(&recurrences)
                .filter_map(|(candidate, recurrence)| {
                    (candidate.delta != 0).then(|| Statement::Assign {
                        place: Place::Local(*recurrence),
                        rvalue: Rvalue::Binary {
                            op: MirBinaryOp::Add,
                            lhs: Operand::Copy(Box::new(Place::Local(*recurrence))),
                            rhs: Operand::Const(ConstValue::I32(candidate.delta)),
                            ty: ScalarType::I32,
                        },
                    })
                }),
        );
    Ok(())
}

fn replace_statement_use(statement: &mut Statement, old: LocalId, new: LocalId) {
    match statement {
        Statement::Assign { place, rvalue } => {
            replace_place_use(place, old, new);
            replace_rvalue_use(rvalue, old, new);
        }
        Statement::Store { address, value, .. } => {
            replace_operand_use(address, old, new);
            replace_operand_use(value, old, new);
        }
        Statement::ZeroInit { place, .. } => replace_place_use(place, old, new),
    }
}

fn replace_terminator_use(terminator: &mut Terminator, old: LocalId, new: LocalId) {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            replace_operand_use(discr, old, new);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter_mut()
                .for_each(|arg| replace_operand_use(arg, old, new));
            if let Some(destination) = destination {
                replace_place_use(destination, old, new);
            }
        }
        Terminator::Return(Some(value)) => replace_operand_use(value, old, new),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn replace_rvalue_use(rvalue: &mut Rvalue, old: LocalId, new: LocalId) {
    match rvalue {
        Rvalue::Use(operand) => replace_operand_use(operand, old, new),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            replace_operand_use(arg, old, new);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            replace_operand_use(lhs, old, new);
            replace_operand_use(rhs, old, new);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => replace_place_use(place, old, new),
    }
}

fn replace_operand_use(operand: &mut Operand, old: LocalId, new: LocalId) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        replace_place_use(place, old, new);
    }
}

fn replace_place_use(place: &mut Place, old: LocalId, new: LocalId) {
    match place {
        Place::Local(local) | Place::Deref(local) if *local == old => *local = new,
        Place::Index { base, index, .. } => {
            replace_place_use(base, old, new);
            replace_operand_use(index, old, new);
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
    }
}

fn operand_is_local(operand: &Operand, local: LocalId) -> bool {
    matches!(operand, Operand::Copy(place) if place.as_ref() == &Place::Local(local))
}
