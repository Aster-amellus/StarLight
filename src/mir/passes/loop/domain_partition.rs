use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::alias::StaticObjectFacts;
use crate::mir::analysis::memory_ssa::MemoryLocation;
use crate::mir::analysis::range::IntRangeFact;
use crate::mir::analysis::scev::ScevValue;
use crate::mir::analysis::value_stability::ValueStability;
use crate::mir::analysis::{SmallObjectValueAnalysis, SmallObjectValueQuery};
use crate::mir::core::cfg::unique_terminator_successors;
use crate::mir::core::expr::{
    assign_copy, assign_i32_binary, assign_i32_const, const_i32, copied_local, copy_local,
    local_address_is_taken, operand_const_i32, resolve_i32_comparison,
};
use crate::mir::core::liveness::{LocalLiveness, peak_register_pressure};
use crate::mir::core::loop_facts::LoopValueContract;
use crate::mir::core::loop_shape::LoopSimplifyForm;
use crate::mir::core::remap::{try_remap_statement, try_remap_terminator};
use crate::mir::core::scalar_transfer::ScalarReplayPolicy;
use crate::mir::core::visit::{
    CopyLoadKind, LocalAccessCounts, map_statement_copy_loads, statement_def_place,
    visit_statement_copy_loads,
};
use crate::mir::pass_manager::{MirPassContext, PassOutcome, PreservedAnalyses, run_one_mir_pass};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::passes::{loop_group, loop_simplify};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator, verify_mir_program,
};

const MAX_PHASE_PREDECESSORS: usize = 8;
const MAX_NEW_STATEMENTS_PER_FUNCTION: usize = 32;
const MAX_INCOMING_VALUES_PER_JOIN: usize = 1;
// PERF: First-iteration peeling removes one branch from every remaining
// iteration. Eight iterations pay back one bounded control-replay block even
// on a short in-order path, while the path/statement caps keep the phase proof
// and duplicated scalar setup small.
const MIN_FIRST_PHASE_TRIP_COUNT: i32 = 8;
const MAX_PEELED_BLOCKS: usize = 12;
const MAX_PEELED_STATEMENTS: usize = 24;
const MAX_STEADY_PREFIX_BLOCKS: usize = 4;
// PERF: One admitted 64-round digest loop contains 13 blocks/60 statements
// after inlining. Splitting it once removes one branch per round; larger
// regions duplicate too much I-cache footprint for that bounded benefit.
const MAX_PHASE_SPLIT_BLOCKS: usize = 16;
const MAX_PHASE_SPLIT_STATEMENTS: usize = 64;
const MIN_PHASE_SPLIT_CONSTANT_TRIP_COUNT: i32 = 16;
// PERF: GreedyRA exposes 25 integer registers. Retain the same five-register
// reserve as the lane transforms; a tightened bound may add only one selector
// and one effective-bound value at the preheader dispatch.
const MAX_MIR_INTEGER_PRESSURE: usize = 20;
const TIGHTENED_BOUND_DISPATCH_VALUES: usize = 2;

/// Partitions exact monotone loop domains and materializes small-object values.
///
/// Control rewrites are limited to one proven monotone tail, one bounded
/// first-iteration region, or two consecutive phases separated by a loop-
/// invariant threshold. Value rewrites require every represented index to be
/// in bounds and MemorySSA to prove that a complete initializer reaches the
/// use. The pass does not construct arbitrary schedule trees.
pub struct LoopDomainPartition;

/// Runs value and pre-structured control rewrites without cloning phase loops
/// before the expensive lane/schedule analyses in `LoopOptimizerPipeline`.
pub(crate) struct EarlyLoopDomainPartition;

/// Reconsiders deferred recursive phase peeling after guard partial inlining.
pub(crate) struct LateLoopDomainPartition;

/// Clones one admitted monotone phase only after expensive MIR memory analyses.
pub(crate) struct FinalLoopDomainPhasePartition;

impl MirPass for LoopDomainPartition {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-domain-partition",
            "STARLIGHT_DISABLE_LOOP_DOMAIN_PARTITION",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        run_domain_partition_pass(program, ctx, self.info(), true)
    }
}

impl MirPass for EarlyLoopDomainPartition {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-domain-partition",
            "STARLIGHT_DISABLE_LOOP_DOMAIN_PARTITION",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        run_domain_partition_pass(program, ctx, self.info(), false)
    }
}

fn run_domain_partition_pass(
    program: &mut MirProgram,
    ctx: &mut MirPassContext,
    info: PassInfo,
    allow_phase_split: bool,
) -> Result<PreservedAnalyses, CompileError> {
    let objects = StaticObjectFacts::new(program);
    FunctionPassDriver::new(
        info,
        AnalysisUsage {
            cfg: true,
            dom: true,
            loops: true,
            alias: true,
            range: true,
            reaching: true,
            scev: true,
            memory: true,
            value_stability: true,
            ..AnalysisUsage::none()
        },
    )
    .run(program, ctx, |function, analyses, counters| {
        optimize_function(function, analyses, &objects, counters, allow_phase_split)
    })
}

impl MirPass for LateLoopDomainPartition {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-domain-partition",
            "STARLIGHT_DISABLE_LOOP_DOMAIN_PARTITION",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(self.info(), AnalysisUsage::scev_loops()).run(
            program,
            ctx,
            optimize_late_control_function,
        )
    }
}

impl MirPass for FinalLoopDomainPhasePartition {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-domain-partition",
            "STARLIGHT_DISABLE_LOOP_DOMAIN_PARTITION",
        )
        .as_nested_pipeline()
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let info = self.info();
        let mut counters = PassCounters::default();
        let mut changes = BTreeMap::new();
        for function in &mut program.functions {
            // PERF: The preceding LoopSimplify already cached CFG and natural
            // loops. Reject functions without the required adjacent guarded loop
            // shape before building SCEV, which is otherwise pure compile cost for
            // the common no-candidate case.
            if !has_adjacent_i32_comparison_syntax(function) {
                continue;
            }
            let structural = ctx.snapshot_function(function, AnalysisUsage::loops());
            if !has_phase_split_shape(function, &structural) {
                continue;
            }
            counters.inc("phase_functions_analyzed");
            let analyses = ctx.snapshot_function(
                function,
                AnalysisUsage {
                    value_stability: true,
                    ..AnalysisUsage::scev_loops()
                },
            );
            let change = optimize_phase_control_function(function, &analyses, &mut counters)?;
            if !change.is_empty() {
                changes.insert(function.symbol, change);
            }
        }
        counters.record(info.name, ctx);
        let outcome = PassOutcome::functions(changes);
        let split_change = outcome.aggregate_change();
        if split_change.is_empty() {
            return Ok(outcome);
        }

        // The split makes the cloned phase guard constant, but the following
        // top-level LoopSimplify does not fold scalar comparisons. Run the
        // existing bounded cleanup immediately so the branch disappears before
        // SSA lowering. Do not reconsider another split here: repeated cloning
        // increased code size and regressed the representative digest loop.
        // PERF: Frozen assembly probes across digest, convolution, matrix, and
        // transpose shapes remove 1-4 final branches with this single cleanup;
        // a second split is deliberately outside this pass's growth budget.
        ctx.analyses.invalidate(&outcome);
        ctx.stats.inc(info.name, "phase_cleanup_runs", 1);
        if ctx.debug.verify_each {
            verify_mir_program(program).map_err(|error| {
                CompileError::new(format!("{error} after pass {} phase split", info.name))
            })?;
        }

        let cleanup = run_one_mir_pass(program, &mut loop_group::ScalarCleanupPipeline, ctx)?;
        let simplify = run_one_mir_pass(program, &mut loop_simplify::LoopSimplify, ctx)?;
        let combined_change = split_change.union(cleanup.change).union(simplify.change);
        Ok(combined_change.preserved())
    }
}

#[derive(Debug, Clone)]
struct TightenedBoundPlan {
    preheader: BasicBlockId,
    header: BasicBlockId,
    guard: BasicBlockId,
    body: BasicBlockId,
    induction: LocalId,
    invariant: LocalId,
    original_bound: LocalId,
    comparison_statement: usize,
}

#[derive(Debug, Clone)]
struct FirstIterationPlan {
    preheader: BasicBlockId,
    header: BasicBlockId,
    guard: BasicBlockId,
    first_target: BasicBlockId,
    steady_target: BasicBlockId,
    region: Vec<BasicBlockId>,
    private_locals: Vec<LocalId>,
}

#[derive(Debug, Clone)]
struct PhaseSplitPlan {
    preheader: BasicBlockId,
    header: BasicBlockId,
    guard: BasicBlockId,
    exit: BasicBlockId,
    induction: LocalId,
    original_bound: Operand,
    threshold: Operand,
    header_comparison_statement: usize,
    lower_target: BasicBlockId,
    upper_target: BasicBlockId,
    region: Vec<BasicBlockId>,
    rank: PhaseSplitRank,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PhaseSplitRank {
    // PERF: A loop containing productive nested work amortizes the one-time
    // phase dispatch; then prefer a known larger trip count and less cloning.
    contains_nested_loop: bool,
    constant_trip_count: i32,
    compactness: usize,
}

enum ControlOptimization {
    None,
    Applied(ChangeSet),
    PendingPhase(PhaseSplitPlan),
}

fn optimize_control_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
    allow_phase_split: bool,
) -> Result<ControlOptimization, CompileError> {
    let mut phase_candidates = Vec::<PhaseSplitPlan>::new();
    for natural_loop in analyses.loops().loops.iter().rev() {
        if let Some(plan) = match_tightened_bound(function, analyses, natural_loop, counters)? {
            apply_tightened_bound(function, plan)?;
            counters.inc("bounds_tightened");
            return Ok(ControlOptimization::Applied(
                ChangeSet::cfg().union(ChangeSet::locals()),
            ));
        }
        if let Some(plan) =
            match_first_iteration(function, analyses, natural_loop, counters, false)?
        {
            apply_first_iteration(function, plan)?;
            counters.inc("first_iterations_peeled");
            return Ok(ControlOptimization::Applied(
                ChangeSet::cfg().union(ChangeSet::locals()),
            ));
        }
        if allow_phase_split {
            if let Some(plan) = match_phase_split(function, analyses, natural_loop, counters)? {
                phase_candidates.push(plan);
            }
        }
    }
    if let Some(plan) = select_admitted_phase_split(function, analyses, phase_candidates, counters)
    {
        return Ok(ControlOptimization::PendingPhase(plan));
    }
    Ok(ControlOptimization::None)
}

fn optimize_late_control_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    for natural_loop in analyses.loops().loops.iter().rev() {
        if let Some(plan) = match_first_iteration(function, analyses, natural_loop, counters, true)?
        {
            apply_first_iteration(function, plan)?;
            counters.inc("first_iterations_peeled");
            return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
        }
    }
    Ok(ChangeSet::none())
}

fn optimize_phase_control_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut phase_candidates = Vec::<PhaseSplitPlan>::new();
    for natural_loop in analyses.loops().loops.iter().rev() {
        if let Some(plan) = match_phase_split(function, analyses, natural_loop, counters)? {
            phase_candidates.push(plan);
        }
    }
    if let Some(plan) = select_admitted_phase_split(function, analyses, phase_candidates, counters)
    {
        apply_phase_split(function, plan)?;
        counters.inc("phases_split");
        return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
    }
    Ok(ChangeSet::none())
}

fn has_adjacent_i32_comparison_syntax(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, header)| {
        let Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &header.terminator
        else {
            return false;
        };
        let Some(header_comparison) = resolve_i32_comparison(header, discr, |_| true) else {
            return false;
        };
        let Some(header_locals) = i32_order_comparison_locals(header_comparison.rvalue) else {
            return false;
        };
        [*false_target, *true_target]
            .into_iter()
            .filter_map(|target| function.blocks.get(target))
            .any(|guard| {
                let Terminator::SwitchBool { discr, .. } = &guard.terminator else {
                    return false;
                };
                resolve_i32_comparison(guard, discr, |_| true)
                    .and_then(|comparison| i32_order_comparison_locals(comparison.rvalue))
                    .is_some_and(|guard_locals| {
                        guard_locals.into_iter().flatten().any(|guard_local| {
                            header_locals
                                .into_iter()
                                .flatten()
                                .any(|header_local| header_local == guard_local)
                        })
                    })
            })
    })
}

fn is_i32_order_comparison(rvalue: &Rvalue) -> bool {
    i32_order_comparison_locals(rvalue).is_some()
}

fn i32_order_comparison_locals(rvalue: &Rvalue) -> Option<[Option<LocalId>; 2]> {
    match rvalue {
        Rvalue::Binary {
            op: MirBinaryOp::Lt | MirBinaryOp::Gt | MirBinaryOp::Ge | MirBinaryOp::Le,
            ty: ScalarType::I32,
            lhs,
            rhs,
        } => Some([copied_local(lhs), copied_local(rhs)]),
        _ => None,
    }
}

fn has_phase_split_shape(function: &MirFunction, analyses: &AnalysisSnapshot) -> bool {
    analyses.loops().loops.iter().any(|natural_loop| {
        if natural_loop.blocks.len() > MAX_PHASE_SPLIT_BLOCKS {
            return false;
        }
        let Some(form) = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop) else {
            return false;
        };
        if form.unique_plain_goto_latch(function).is_none()
            || form.dedicated_exits().len() != 1
            || !form
                .region()
                .has_only_header_exit(form.header(), form.dedicated_exits().first().copied())
        {
            return false;
        }
        let Some(header) = function.blocks.get(form.header()) else {
            return false;
        };
        let Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } = header.terminator
        else {
            return false;
        };
        let body = match (
            natural_loop.blocks.contains(&false_target),
            natural_loop.blocks.contains(&true_target),
        ) {
            (true, false) => false_target,
            (false, true) => true_target,
            _ => return false,
        };
        if analyses.cfg().predecessors(body) != [form.header()] {
            return false;
        }
        let Some(guard) = function.blocks.get(body) else {
            return false;
        };
        let Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &guard.terminator
        else {
            return false;
        };
        if !natural_loop.blocks.contains(false_target) || !natural_loop.blocks.contains(true_target)
        {
            return false;
        }
        resolve_i32_comparison(guard, discr, |_| true)
            .is_some_and(|comparison| is_i32_order_comparison(comparison.rvalue))
    })
}

fn match_tightened_bound(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    counters: &mut PassCounters,
) -> Result<Option<TightenedBoundPlan>, CompileError> {
    let Some(form) = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop) else {
        return Ok(None);
    };
    let Some(control) = analyses.exact_forward_lt_loop(function, natural_loop) else {
        return Ok(None);
    };
    if !control.has_zero_start_unit_step()
        || form.preheader() != control.preheader
        || form.header() != control.header
        || form.dedicated_exits() != [control.exit]
    {
        return Ok(None);
    }
    let Some(original_bound) = copied_local(&control.bound) else {
        return Ok(None);
    };
    let Some(guard) = function.blocks.get(control.body) else {
        return Ok(None);
    };
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &guard.terminator
    else {
        return Ok(None);
    };
    let Some(comparison) = resolve_i32_comparison(guard, discr, |_| true) else {
        return Ok(None);
    };
    let Rvalue::Binary {
        op: MirBinaryOp::Lt,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = comparison.rvalue
    else {
        return Ok(None);
    };
    let Some(invariant) = copied_local(lhs) else {
        return Ok(None);
    };
    if copied_local(rhs) != Some(control.induction) || invariant == original_bound {
        return Ok(None);
    }
    let (comparison_false, comparison_true) =
        comparison_truth_targets(*false_target, *true_target, comparison.inverted);
    if comparison_true != control.exit
        || !natural_loop.blocks.contains(&comparison_false)
        || analyses.cfg().predecessors(control.body) != [control.header]
    {
        return Ok(None);
    }
    if form.region().exit_edges().iter().any(|edge| {
        edge.to != control.exit || (edge.from != control.header && edge.from != control.body)
    }) {
        return Ok(None);
    }

    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if loop_boundary_operand_stability(
        function,
        analyses,
        natural_loop,
        &copy_local(original_bound),
    ) != BoundaryStability::Stable
        || loop_boundary_operand_stability(function, analyses, natural_loop, &copy_local(invariant))
            != BoundaryStability::Stable
    {
        counters.inc("rejected_changing_bound");
        return Ok(None);
    }
    let values = LoopValueContract::analyze(function, analyses.cfg(), &form)?;
    if !control_blocks_are_private_total(function, &values, &[control.header, control.body]) {
        counters.inc("rejected_observable_control");
        return Ok(None);
    }

    let original_pressure = peak_register_pressure(function, analyses.cfg(), &loop_blocks).integer;
    let preheader_blocks = HashSet::from([control.preheader]);
    let dispatch_pressure = peak_register_pressure(function, analyses.cfg(), &preheader_blocks)
        .integer
        .saturating_add(TIGHTENED_BOUND_DISPATCH_VALUES);
    counters.add("candidate_integer_pressure", original_pressure);
    counters.add("projected_dispatch_integer_pressure", dispatch_pressure);
    if dispatch_pressure > original_pressure.max(MAX_MIR_INTEGER_PRESSURE) {
        counters.inc("rejected_control_pressure");
        return Ok(None);
    }

    Ok(Some(TightenedBoundPlan {
        preheader: control.preheader,
        header: control.header,
        guard: control.body,
        body: comparison_false,
        induction: control.induction,
        invariant,
        original_bound,
        comparison_statement: control.comparison_statement,
    }))
}

fn match_first_iteration(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    counters: &mut PassCounters,
    allow_self_recursive_call: bool,
) -> Result<Option<FirstIterationPlan>, CompileError> {
    let Some(form) = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop) else {
        return Ok(None);
    };
    let Some(control) = analyses.exact_forward_lt_loop(function, natural_loop) else {
        return Ok(None);
    };
    let Some(trip_count) = operand_const_i32(&control.bound) else {
        return Ok(None);
    };
    if !control.has_zero_start_unit_step()
        || trip_count < MIN_FIRST_PHASE_TRIP_COUNT
        || form.preheader() != control.preheader
        || form.header() != control.header
        || form.unique_plain_goto_latch(function) != Some(control.latch)
        || form.dedicated_exits() != [control.exit]
        || !form
            .region()
            .has_only_header_exit(control.header, Some(control.exit))
    {
        return Ok(None);
    }
    let Some(guard) = function.blocks.get(control.body) else {
        return Ok(None);
    };
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &guard.terminator
    else {
        return Ok(None);
    };
    let Some(comparison) = resolve_i32_comparison(guard, discr, |_| true) else {
        return Ok(None);
    };
    if !is_positive_induction_test(comparison.rvalue, control.induction) {
        return Ok(None);
    }
    let (first_target, steady_target) =
        comparison_truth_targets(*false_target, *true_target, comparison.inverted);
    if analyses.cfg().predecessors(control.body) != [control.header]
        || !natural_loop.blocks.contains(&first_target)
        || !natural_loop.blocks.contains(&steady_target)
    {
        return Ok(None);
    }

    let values = LoopValueContract::analyze(function, analyses.cfg(), &form)?;
    if !control_blocks_are_private_total(function, &values, &[control.header, control.body]) {
        counters.inc("rejected_observable_control");
        return Ok(None);
    }
    if local_address_is_taken(function, control.induction) {
        counters.inc("rejected_addressed_induction");
        return Ok(None);
    }
    let Some(first_region) = acyclic_first_iteration_region(
        function,
        natural_loop,
        first_target,
        control.latch,
        control.header,
    ) else {
        return Ok(None);
    };
    if !steady_prefix_rejoins_first_path(function, natural_loop, steady_target, &first_region) {
        return Ok(None);
    }
    if !allow_self_recursive_call
        && first_region.iter().any(|block| {
            matches!(
                function.blocks.get(*block).map(|block| &block.terminator),
                Some(Terminator::Call { callee, .. }) if *callee == function.symbol
            )
        })
    {
        // Recursive-guard partial inlining relies on the original canonical
        // counted loop. Defer this candidate until that pass has guarded the
        // residual call, then clone the already proven wrapper exactly once.
        counters.inc("deferred_recursive_call");
        return Ok(None);
    }
    let region_statement_count = first_region
        .iter()
        .filter_map(|block| function.blocks.get(*block))
        .map(|block| block.statements.len())
        .sum::<usize>();
    let control_statement_count = function
        .blocks
        .get(control.header)
        .map_or(0, |block| block.statements.len())
        .saturating_add(guard.statements.len());
    if first_region.len() > MAX_PEELED_BLOCKS
        || region_statement_count
            .checked_add(control_statement_count)
            .is_none_or(|count| count > MAX_PEELED_STATEMENTS)
    {
        counters.inc("rejected_control_growth");
        return Ok(None);
    }
    let private_locals = first_iteration_private_locals(
        function,
        &values,
        &[control.header, control.body],
        &first_region,
    );

    Ok(Some(FirstIterationPlan {
        preheader: control.preheader,
        header: control.header,
        guard: control.body,
        first_target,
        steady_target,
        region: first_region,
        private_locals,
    }))
}

fn match_phase_split(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    counters: &mut PassCounters,
) -> Result<Option<PhaseSplitPlan>, CompileError> {
    let Some(form) = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop) else {
        return Ok(None);
    };
    let Some(control) = analyses.exact_forward_lt_loop(function, natural_loop) else {
        return Ok(None);
    };
    if !control.has_zero_start_unit_step()
        || form.preheader() != control.preheader
        || form.header() != control.header
        || form.unique_plain_goto_latch(function) != Some(control.latch)
        || form.dedicated_exits() != [control.exit]
        || !form
            .region()
            .has_only_header_exit(control.header, Some(control.exit))
    {
        return Ok(None);
    }
    let Some(preheader) = function.blocks.get(control.preheader) else {
        return Ok(None);
    };
    if !matches!(preheader.terminator, Terminator::Goto(target) if target == control.header) {
        return Ok(None);
    }
    let Some(guard) = function.blocks.get(control.body) else {
        return Ok(None);
    };
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &guard.terminator
    else {
        return Ok(None);
    };
    if analyses.cfg().predecessors(control.body) != [control.header]
        || !natural_loop.blocks.contains(false_target)
        || !natural_loop.blocks.contains(true_target)
    {
        return Ok(None);
    }
    let Some(comparison) = resolve_i32_comparison(guard, discr, |_| true) else {
        return Ok(None);
    };
    let Some((threshold, lower_on_true)) = phase_lt_boundary(comparison.rvalue, control.induction)
    else {
        return Ok(None);
    };
    let (comparison_false, comparison_true) =
        comparison_truth_targets(*false_target, *true_target, comparison.inverted);
    let (lower_target, upper_target) = if lower_on_true {
        (comparison_true, comparison_false)
    } else {
        (comparison_false, comparison_true)
    };
    if lower_target == upper_target || threshold == control.bound {
        counters.inc("rejected_unprofitable_phase");
        return Ok(None);
    }

    let boundary_locals = [copied_local(&control.bound), copied_local(&threshold)];
    if boundary_locals
        .into_iter()
        .flatten()
        .any(|local| local == control.induction)
    {
        counters.inc("rejected_changing_phase_boundary");
        return Ok(None);
    }
    let boundary_stability = [
        loop_boundary_operand_stability(function, analyses, natural_loop, &control.bound),
        loop_boundary_operand_stability(function, analyses, natural_loop, &threshold),
    ];
    if boundary_stability.contains(&BoundaryStability::Changing) {
        counters.inc("rejected_changing_phase_boundary");
        return Ok(None);
    }
    if boundary_stability
        .into_iter()
        .any(|stability| stability != BoundaryStability::Stable)
    {
        counters.inc("rejected_unknown_phase_boundary");
        return Ok(None);
    }

    let values = LoopValueContract::analyze(function, analyses.cfg(), &form)?;
    if values.has_address_exposed_defs() {
        counters.inc("rejected_addressed_phase_state");
        return Ok(None);
    }

    let region_statement_count = natural_loop
        .blocks
        .iter()
        .filter_map(|block| function.blocks.get(*block))
        .map(|block| block.statements.len())
        .sum::<usize>();
    if natural_loop.blocks.len() > MAX_PHASE_SPLIT_BLOCKS
        || region_statement_count > MAX_PHASE_SPLIT_STATEMENTS
    {
        counters.inc("rejected_phase_growth");
        return Ok(None);
    }
    let contains_nested_loop = analyses.loops().loops.iter().any(|inner| {
        inner.header != natural_loop.header && natural_loop.blocks.contains(&inner.header)
    });
    let constant_trip_count = operand_const_i32(&control.bound)
        .filter(|bound| *bound >= MIN_PHASE_SPLIT_CONSTANT_TRIP_COUNT)
        .unwrap_or(0);
    let constant_trip_is_profitable = constant_trip_count != 0;
    if !constant_trip_is_profitable && !contains_nested_loop {
        counters.inc("rejected_unprofitable_phase");
        return Ok(None);
    }

    let mut region = natural_loop.blocks.clone();
    region.sort_by_key(|block| block.raw());
    Ok(Some(PhaseSplitPlan {
        preheader: control.preheader,
        header: control.header,
        guard: control.body,
        exit: control.exit,
        induction: control.induction,
        original_bound: control.bound,
        threshold,
        header_comparison_statement: control.comparison_statement,
        lower_target,
        upper_target,
        region,
        rank: PhaseSplitRank {
            contains_nested_loop,
            constant_trip_count,
            compactness: MAX_PHASE_SPLIT_STATEMENTS - region_statement_count,
        },
    }))
}

fn select_admitted_phase_split(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    mut candidates: Vec<PhaseSplitPlan>,
    counters: &mut PassCounters,
) -> Option<PhaseSplitPlan> {
    candidates.sort_by(|lhs, rhs| rhs.rank.cmp(&lhs.rank));
    let mut liveness = None::<LocalLiveness>;
    for plan in candidates {
        // PERF: Rank structural candidates before constructing whole-function
        // liveness. Constant boundaries add no live value, so their previous
        // pressure test was an identity and can be admitted without a fixed
        // point. Dynamic candidates share one liveness solution.
        let added_pressure = usize::from(
            operand_const_i32(&plan.original_bound).is_none()
                || operand_const_i32(&plan.threshold).is_none(),
        );
        if added_pressure == 0 {
            counters.inc("phase_zero_added_pressure");
            return Some(plan);
        }
        let liveness = liveness.get_or_insert_with(|| LocalLiveness::new(function, analyses.cfg()));
        let loop_blocks = plan.region.iter().copied().collect::<HashSet<_>>();
        let original_pressure = liveness.peak_in_blocks(function, &loop_blocks).integer;
        let projected_pressure = original_pressure.saturating_add(added_pressure);
        counters.add("phase_candidate_integer_pressure", original_pressure);
        counters.add("phase_projected_integer_pressure", projected_pressure);
        if projected_pressure <= original_pressure.max(MAX_MIR_INTEGER_PRESSURE) {
            return Some(plan);
        }
        counters.inc("rejected_phase_pressure");
    }
    None
}

/// Normalizes only comparisons whose phase boundary is exact without adding
/// one to the threshold. The bool says whether the comparison being true is
/// the lower (`iv < threshold`) domain.
fn phase_lt_boundary(rvalue: &Rvalue, induction: LocalId) -> Option<(Operand, bool)> {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    match op {
        MirBinaryOp::Lt if copied_local(lhs) == Some(induction) => Some((rhs.clone(), true)),
        MirBinaryOp::Gt if copied_local(rhs) == Some(induction) => Some((lhs.clone(), true)),
        MirBinaryOp::Ge if copied_local(lhs) == Some(induction) => Some((rhs.clone(), false)),
        MirBinaryOp::Le if copied_local(rhs) == Some(induction) => Some((lhs.clone(), false)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundaryStability {
    Stable,
    Changing,
    Unknown,
}

fn loop_boundary_operand_stability(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    operand: &Operand,
) -> BoundaryStability {
    match analyses
        .try_value_stability()
        .map(|stability| stability.is_loop_invariant(function, natural_loop, operand))
    {
        Some(ValueStability::Stable(_)) => BoundaryStability::Stable,
        Some(ValueStability::DirectlyModified | ValueStability::IndirectlyClobbered) => {
            BoundaryStability::Changing
        }
        Some(ValueStability::Consumed | ValueStability::Unknown(_)) | None => {
            BoundaryStability::Unknown
        }
    }
}

fn comparison_truth_targets(
    false_target: BasicBlockId,
    true_target: BasicBlockId,
    inverted: bool,
) -> (BasicBlockId, BasicBlockId) {
    if inverted {
        (true_target, false_target)
    } else {
        (false_target, true_target)
    }
}

fn is_positive_induction_test(rvalue: &Rvalue, induction: LocalId) -> bool {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return false;
    };
    match op {
        MirBinaryOp::Gt => {
            copied_local(lhs) == Some(induction) && operand_const_i32(rhs) == Some(0)
        }
        MirBinaryOp::Lt => {
            operand_const_i32(lhs) == Some(0) && copied_local(rhs) == Some(induction)
        }
        _ => false,
    }
}

fn control_blocks_are_private_total(
    function: &MirFunction,
    values: &LoopValueContract,
    blocks: &[BasicBlockId],
) -> bool {
    blocks.iter().all(|block_id| {
        function.blocks.get(*block_id).is_some_and(|block| {
            block.statements.iter().all(|statement| {
                let Statement::Assign {
                    place: Place::Local(local),
                    rvalue,
                } = statement
                else {
                    return false;
                };
                values.is_rewrite_private(*local)
                    && !matches!(rvalue, Rvalue::AddressOf(_))
                    && ScalarReplayPolicy::LocalOrAddress.accepts_rvalue(rvalue)
            })
        })
    })
}

fn first_iteration_private_locals(
    function: &MirFunction,
    values: &LoopValueContract,
    controls: &[BasicBlockId],
    region: &[BasicBlockId],
) -> Vec<LocalId> {
    let accesses = LocalAccessCounts::analyze(function);
    let mut candidates = BTreeSet::new();
    for block_id in controls.iter().chain(region) {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            if let Some(Place::Local(local)) = statement_def_place(statement) {
                candidates.insert(*local);
            }
        }
        if let Terminator::Call {
            destination: Some(Place::Local(local)),
            ..
        } = &block.terminator
        {
            candidates.insert(*local);
        }
    }
    candidates
        .into_iter()
        .filter(|local| {
            accesses.definition_count(*local) == 1
                && values.is_rewrite_private(*local)
                && function.locals.get(*local).is_some_and(|declaration| {
                    declaration.kind == LocalKind::Temp && declaration.object.is_none()
                })
                && !local_address_is_taken(function, *local)
        })
        .collect()
}

fn acyclic_first_iteration_region(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    start: BasicBlockId,
    latch: BasicBlockId,
    header: BasicBlockId,
) -> Option<Vec<BasicBlockId>> {
    fn visit(
        function: &MirFunction,
        natural_loop: &NaturalLoop,
        block_id: BasicBlockId,
        latch: BasicBlockId,
        header: BasicBlockId,
        visiting: &mut HashSet<BasicBlockId>,
        complete: &mut BTreeSet<BasicBlockId>,
    ) -> Option<()> {
        if complete.contains(&block_id) {
            return Some(());
        }
        if block_id == header
            || !natural_loop.blocks.contains(&block_id)
            || !visiting.insert(block_id)
            || complete.len().saturating_add(visiting.len()) > MAX_PEELED_BLOCKS
        {
            return None;
        }
        let block = function.blocks.get(block_id)?;
        if block_id == latch {
            if !matches!(block.terminator, Terminator::Goto(target) if target == header) {
                return None;
            }
        } else {
            let successors = unique_terminator_successors(&block.terminator);
            if successors.is_empty() {
                return None;
            }
            for successor in successors {
                visit(
                    function,
                    natural_loop,
                    successor,
                    latch,
                    header,
                    visiting,
                    complete,
                )?;
            }
        }
        visiting.remove(&block_id);
        complete.insert(block_id);
        Some(())
    }

    let mut visiting = HashSet::new();
    let mut complete = BTreeSet::new();
    visit(
        function,
        natural_loop,
        start,
        latch,
        header,
        &mut visiting,
        &mut complete,
    )?;
    complete
        .contains(&latch)
        .then(|| complete.into_iter().collect())
}

fn steady_prefix_rejoins_first_path(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    start: BasicBlockId,
    first_path: &[BasicBlockId],
) -> bool {
    let first = first_path.iter().copied().collect::<HashSet<_>>();
    let mut seen = HashSet::new();
    let mut cursor = start;
    for _ in 0..=MAX_STEADY_PREFIX_BLOCKS {
        if first.contains(&cursor) {
            return true;
        }
        if !natural_loop.blocks.contains(&cursor) || !seen.insert(cursor) {
            return false;
        }
        let Some(block) = function.blocks.get(cursor) else {
            return false;
        };
        let Terminator::Goto(target) = block.terminator else {
            return false;
        };
        cursor = target;
    }
    false
}

fn apply_tightened_bound(
    function: &mut MirFunction,
    plan: TightenedBoundPlan,
) -> Result<(), CompileError> {
    let effective_bound = function.push_temp(MirType::I32);
    let selector = function.push_temp(MirType::I32);
    let [clipped, original] = function
        .next_block_ids()
        .ok_or_else(|| CompileError::new("too many MIR blocks for loop bound tightening"))?;
    for (expected, block) in [
        BasicBlock::goto(
            vec![assign_i32_binary(
                effective_bound,
                MirBinaryOp::Add,
                copy_local(plan.invariant),
                const_i32(1),
            )],
            plan.header,
        ),
        BasicBlock::goto(
            vec![assign_copy(effective_bound, plan.original_bound)],
            plan.header,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let expected = [clipped, original][expected];
        if function.blocks.push(block) != expected {
            return Err(CompileError::new(
                "internal error: loop bound block allocation changed",
            ));
        }
    }

    let preheader = function
        .blocks
        .get_mut(plan.preheader)
        .ok_or_else(|| CompileError::new("internal error: missing tightened-bound preheader"))?;
    if preheader.terminator != Terminator::Goto(plan.header) {
        return Err(CompileError::new(
            "internal error: tightened-bound preheader changed",
        ));
    }
    // PERF: One preheader comparison replaces the monotone tail guard on
    // every productive iteration. `invariant < original_bound` also proves
    // the selected `invariant + 1` cannot overflow signed i32.
    preheader.statements.push(assign_i32_binary(
        selector,
        MirBinaryOp::Lt,
        copy_local(plan.invariant),
        copy_local(plan.original_bound),
    ));
    preheader.terminator = Terminator::SwitchBool {
        discr: copy_local(selector),
        false_target: original,
        true_target: clipped,
    };

    let header = function
        .blocks
        .get_mut(plan.header)
        .ok_or_else(|| CompileError::new("internal error: missing tightened-bound header"))?;
    let Some(Statement::Assign {
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
        ..
    }) = header.statements.get_mut(plan.comparison_statement)
    else {
        return Err(CompileError::new(
            "internal error: tightened-bound comparison changed",
        ));
    };
    if copied_local(lhs) != Some(plan.induction) {
        return Err(CompileError::new(
            "internal error: tightened-bound induction changed",
        ));
    }
    *rhs = copy_local(effective_bound);
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &mut header.terminator
    else {
        return Err(CompileError::new(
            "internal error: tightened-bound header lost switch",
        ));
    };
    if *true_target == plan.guard {
        *true_target = plan.body;
    } else if *false_target == plan.guard {
        *false_target = plan.body;
    } else {
        return Err(CompileError::new(
            "internal error: tightened-bound body edge changed",
        ));
    }
    Ok(())
}

fn apply_first_iteration(
    function: &mut MirFunction,
    plan: FirstIterationPlan,
) -> Result<(), CompileError> {
    let mut local_map = BTreeMap::new();
    for local in &plan.private_locals {
        let declaration = function.locals.get(*local).cloned().ok_or_else(|| {
            CompileError::new("internal error: missing first-phase private local")
        })?;
        local_map.insert(*local, function.locals.push(declaration));
    }
    let remap_local =
        |local| Ok::<LocalId, CompileError>(local_map.get(&local).copied().unwrap_or(local));
    let mut control_statements = Some(
        function
            .blocks
            .get(plan.header)
            .ok_or_else(|| CompileError::new("internal error: missing first-phase header"))?
            .statements
            .iter()
            .chain(
                function
                    .blocks
                    .get(plan.guard)
                    .ok_or_else(|| CompileError::new("internal error: missing first-phase guard"))?
                    .statements
                    .iter(),
            )
            .map(|statement| try_remap_statement(statement, &remap_local))
            .collect::<Result<Vec<_>, CompileError>>()?,
    );
    let ids = function
        .next_block_ids_vec(plan.region.len())
        .ok_or_else(|| CompileError::new("too many MIR blocks for first-iteration peeling"))?;
    let block_map = plan
        .region
        .iter()
        .copied()
        .zip(ids.iter().copied())
        .collect::<BTreeMap<_, _>>();
    let first_entry = block_map.get(&plan.first_target).copied().ok_or_else(|| {
        CompileError::new("internal error: first-phase entry escaped cloned region")
    })?;
    let mut clones = Vec::with_capacity(plan.region.len());
    for block_id in &plan.region {
        let mut block =
            function.blocks.get(*block_id).cloned().ok_or_else(|| {
                CompileError::new("internal error: missing first-phase region block")
            })?;
        block.statements = block
            .statements
            .iter()
            .map(|statement| try_remap_statement(statement, &remap_local))
            .collect::<Result<Vec<_>, CompileError>>()?;
        block.terminator = try_remap_terminator(&block.terminator, &remap_local, &|target| {
            if target == plan.header {
                Ok(target)
            } else {
                block_map.get(&target).copied().ok_or_else(|| {
                    CompileError::new("internal error: first-phase region edge escaped")
                })
            }
        })?;
        if *block_id == plan.first_target {
            let mut statements = control_statements.take().ok_or_else(|| {
                CompileError::new("internal error: first-phase controls replayed twice")
            })?;
            statements.append(&mut block.statements);
            block.statements = statements;
        }
        clones.push(block);
    }
    for (expected, block) in ids.into_iter().zip(clones) {
        if function.blocks.push(block) != expected {
            return Err(CompileError::new(
                "internal error: first-phase block allocation changed",
            ));
        }
    }

    let preheader = function
        .blocks
        .get_mut(plan.preheader)
        .ok_or_else(|| CompileError::new("internal error: missing first-iteration preheader"))?;
    if preheader.terminator != Terminator::Goto(plan.header) {
        return Err(CompileError::new(
            "internal error: first-iteration preheader changed",
        ));
    }
    // PERF: Clone the bounded IV=0 region only after recursive guards have
    // been formed. This preserves their base-call bypass on the peeled call;
    // the original canonical loop resumes at IV=1 without the phase branch.
    preheader.terminator = Terminator::Goto(first_entry);
    let guard = function
        .blocks
        .get_mut(plan.guard)
        .ok_or_else(|| CompileError::new("internal error: missing first-phase guard"))?;
    guard.terminator = Terminator::Goto(plan.steady_target);
    Ok(())
}

fn apply_phase_split(function: &mut MirFunction, plan: PhaseSplitPlan) -> Result<(), CompileError> {
    let effective_bound = function.push_temp(MirType::I32);
    let selector = function.push_temp(MirType::I32);
    let block_count = plan
        .region
        .len()
        .checked_add(2)
        .ok_or_else(|| CompileError::new("too many MIR blocks for loop phase splitting"))?;
    let ids = function
        .next_block_ids_vec(block_count)
        .ok_or_else(|| CompileError::new("too many MIR blocks for loop phase splitting"))?;
    let (clone_ids, selectors) = ids.split_at(plan.region.len());
    let [use_original_bound, use_threshold] = selectors else {
        return Err(CompileError::new(
            "internal error: invalid phase selector allocation",
        ));
    };
    let block_map = plan
        .region
        .iter()
        .copied()
        .zip(clone_ids.iter().copied())
        .collect::<BTreeMap<_, _>>();
    let clone_header = block_map
        .get(&plan.header)
        .copied()
        .ok_or_else(|| CompileError::new("internal error: phase clone lost loop header"))?;
    let clone_upper_target = block_map
        .get(&plan.upper_target)
        .copied()
        .ok_or_else(|| CompileError::new("internal error: phase clone lost upper-domain target"))?;

    let identity_local = |local| Ok::<LocalId, CompileError>(local);
    let mut clones = Vec::with_capacity(plan.region.len());
    for block_id in &plan.region {
        let mut block = function
            .blocks
            .get(*block_id)
            .cloned()
            .ok_or_else(|| CompileError::new("internal error: missing loop phase block"))?;
        block.terminator = try_remap_terminator(&block.terminator, &identity_local, &|target| {
            if let Some(mapped) = block_map.get(&target) {
                Ok(*mapped)
            } else if target == plan.exit {
                Ok(target)
            } else {
                Err(CompileError::new(
                    "internal error: loop phase edge escaped dedicated exit",
                ))
            }
        })?;
        if *block_id == plan.guard {
            block.terminator = Terminator::Goto(clone_upper_target);
        }
        clones.push(block);
    }
    for (expected, block) in clone_ids.iter().copied().zip(clones) {
        if function.blocks.push(block) != expected {
            return Err(CompileError::new(
                "internal error: loop phase block allocation changed",
            ));
        }
    }
    for (expected, operand) in [
        (*use_original_bound, plan.original_bound.clone()),
        (*use_threshold, plan.threshold.clone()),
    ] {
        let block = BasicBlock::goto(
            vec![assign_i32_operand(effective_bound, operand)],
            plan.header,
        );
        if function.blocks.push(block) != expected {
            return Err(CompileError::new(
                "internal error: loop phase selector allocation changed",
            ));
        }
    }

    let preheader = function
        .blocks
        .get_mut(plan.preheader)
        .ok_or_else(|| CompileError::new("internal error: missing loop phase preheader"))?;
    if preheader.terminator != Terminator::Goto(plan.header) {
        return Err(CompileError::new(
            "internal error: loop phase preheader changed",
        ));
    }
    // PERF: One signed selector and a two-way copy compute
    // `min(original_bound, threshold)` without overflow. That setup replaces
    // one monotone branch in every admitted loop iteration.
    preheader.statements.push(assign_i32_binary(
        selector,
        MirBinaryOp::Lt,
        plan.original_bound.clone(),
        plan.threshold.clone(),
    ));
    preheader.terminator = Terminator::SwitchBool {
        discr: copy_local(selector),
        false_target: *use_threshold,
        true_target: *use_original_bound,
    };

    let header = function
        .blocks
        .get_mut(plan.header)
        .ok_or_else(|| CompileError::new("internal error: missing lower phase header"))?;
    let Some(Statement::Assign {
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
        ..
    }) = header.statements.get_mut(plan.header_comparison_statement)
    else {
        return Err(CompileError::new(
            "internal error: lower phase comparison changed",
        ));
    };
    if copied_local(lhs) != Some(plan.induction) {
        return Err(CompileError::new(
            "internal error: lower phase induction changed",
        ));
    }
    *rhs = copy_local(effective_bound);
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &mut header.terminator
    else {
        return Err(CompileError::new(
            "internal error: lower phase header lost switch",
        ));
    };
    if *false_target == plan.exit {
        *false_target = clone_header;
    } else if *true_target == plan.exit {
        *true_target = clone_header;
    } else {
        return Err(CompileError::new(
            "internal error: lower phase exit edge changed",
        ));
    }

    let guard = function
        .blocks
        .get_mut(plan.guard)
        .ok_or_else(|| CompileError::new("internal error: missing lower phase guard"))?;
    guard.terminator = Terminator::Goto(plan.lower_target);
    Ok(())
}

fn assign_i32_operand(destination: LocalId, operand: Operand) -> Statement {
    Statement::Assign {
        place: Place::Local(destination),
        rvalue: Rvalue::Use(operand),
    }
}

#[derive(Debug, Clone)]
enum Materialization {
    Local(i32),
    Incoming(Vec<(BasicBlockId, i32)>),
}

#[derive(Debug, Clone)]
struct LoadPlan {
    block: BasicBlockId,
    statement: usize,
    place: Place,
    kind: CopyLoadKind,
    materialization: Materialization,
}

#[derive(Debug, Clone)]
struct AppliedReplacement {
    place: Place,
    kind: CopyLoadKind,
    local: LocalId,
}

#[derive(Debug, Clone)]
struct PreparedPlan {
    plan: LoadPlan,
    local: LocalId,
    direct_destination: bool,
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    objects: &StaticObjectFacts,
    counters: &mut PassCounters,
    allow_phase_split: bool,
) -> Result<ChangeSet, CompileError> {
    match optimize_control_function(function, analyses, counters, allow_phase_split)? {
        ControlOptimization::Applied(change) => Ok(change),
        ControlOptimization::PendingPhase(plan) => {
            // PERF: Rewrite complete small-object loads before cloning the
            // loop. The phase matcher only references exact scalar guards, so
            // value replacement cannot invalidate its block or statement IDs.
            let value_change = optimize_value_function(function, analyses, objects, counters)?;
            apply_phase_split(function, plan)?;
            counters.inc("phases_split");
            Ok(value_change.union(ChangeSet::cfg().union(ChangeSet::locals())))
        }
        ControlOptimization::None => optimize_value_function(function, analyses, objects, counters),
    }
}

fn optimize_value_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    objects: &StaticObjectFacts,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let reaching = analyses.reaching.as_ref().ok_or_else(|| {
        CompileError::new("internal error: domain partition requires reaching definitions")
    })?;
    let value_stability = analyses.try_value_stability().ok_or_else(|| {
        CompileError::new("internal error: domain partition requires value stability")
    })?;
    let values = SmallObjectValueAnalysis::new(
        function,
        objects,
        analyses.cfg(),
        analyses.dom(),
        analyses.loops(),
        analyses.scev(),
        reaching,
        analyses.memory(),
        value_stability,
    );
    counters.add("objects_analyzed", values.object_count());
    if values.object_count() == 0 {
        return Ok(ChangeSet::none());
    }

    let loop_blocks = analyses
        .loops()
        .loops
        .iter()
        .flat_map(|natural_loop| natural_loop.blocks.iter().copied())
        .collect::<HashSet<_>>();
    let induction_domains = induction_domains_by_block(function, analyses);
    let empty_domains = BTreeMap::new();
    let mut plans = Vec::<LoadPlan>::new();
    let mut planned_statements = 0usize;

    for (block_id, block) in function.blocks.iter() {
        if !loop_blocks.contains(&block_id) {
            continue;
        }
        let Some(mut state) = analyses.range().in_state(block_id).cloned() else {
            continue;
        };
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let location = MemoryLocation::Statement {
                block: block_id.raw(),
                index: statement_index,
            };
            let mut candidates = Vec::new();
            visit_statement_copy_loads(statement, &mut |place, kind| {
                let query = values.query_place(
                    place,
                    &state,
                    induction_domains.get(&block_id).unwrap_or(&empty_domains),
                    location,
                    block_id,
                    function,
                    objects,
                    analyses.alias(),
                    analyses.memory(),
                    analyses.dom(),
                );
                if !matches!(query, SmallObjectValueQuery::NotTracked) {
                    candidates.push((place.clone(), kind, query));
                    true
                } else {
                    false
                }
            });

            for (place, kind, query) in candidates {
                counters.inc("load_candidates");
                let materialization = match query {
                    SmallObjectValueQuery::Constant(value) => Some(Materialization::Local(value)),
                    SmallObjectValueQuery::Dynamic => phase_materialization(
                        function,
                        analyses,
                        objects,
                        &values,
                        block_id,
                        location,
                        &place,
                        induction_domains.get(&block_id).unwrap_or(&empty_domains),
                    ),
                    SmallObjectValueQuery::Clobbered => {
                        counters.inc("rejected_clobber");
                        None
                    }
                    SmallObjectValueQuery::UnknownDomain => {
                        counters.inc("rejected_unknown_domain");
                        None
                    }
                    SmallObjectValueQuery::NotTracked => None,
                };
                let Some(materialization) = materialization else {
                    continue;
                };
                if matches!(materialization, Materialization::Incoming(_)) {
                    // PERF: Values materialized on predecessor edges remain
                    // live through the join. Keeping one value per join avoids
                    // the extra callee-save traffic observed when two table
                    // values were promoted across the same crypto phase join.
                    if plans
                        .iter()
                        .filter(|plan| {
                            plan.block == block_id
                                && matches!(plan.materialization, Materialization::Incoming(_))
                        })
                        .count()
                        >= MAX_INCOMING_VALUES_PER_JOIN
                    {
                        counters.inc("rejected_join_pressure");
                        continue;
                    }
                }
                let cost = materialization_cost(&materialization);
                if planned_statements
                    .checked_add(cost)
                    .is_none_or(|total| total > MAX_NEW_STATEMENTS_PER_FUNCTION)
                {
                    counters.inc("rejected_growth");
                    continue;
                }
                planned_statements += cost;
                plans.push(LoadPlan {
                    block: block_id,
                    statement: statement_index,
                    place,
                    kind,
                    materialization,
                });
            }
            state.transfer_statement(statement);
        }
    }

    if plans.is_empty() {
        return Ok(ChangeSet::none());
    }

    let added_locals = apply_plans(function, plans, counters)?;
    let changes = ChangeSet::scalar_values().union(ChangeSet::memory());
    Ok(if added_locals {
        changes.union(ChangeSet::locals())
    } else {
        changes
    })
}

fn materialization_cost(materialization: &Materialization) -> usize {
    match materialization {
        Materialization::Local(_) => 1,
        Materialization::Incoming(incoming) => incoming.len(),
    }
}

#[allow(clippy::too_many_arguments)]
fn phase_materialization(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    objects: &StaticObjectFacts,
    values: &SmallObjectValueAnalysis,
    block: BasicBlockId,
    location: MemoryLocation,
    place: &Place,
    induction_domains: &BTreeMap<LocalId, (i32, i32)>,
) -> Option<Materialization> {
    let predecessors = analyses.cfg().predecessors(block);
    if !(2..=MAX_PHASE_PREDECESSORS).contains(&predecessors.len()) {
        return None;
    }

    let mut incoming = Vec::with_capacity(predecessors.len());
    for predecessor in predecessors {
        let predecessor_block = function.blocks.get(*predecessor)?;
        if !matches!(predecessor_block.terminator, Terminator::Goto(target) if target == block) {
            return None;
        }
        let mut state = analyses.range().in_state(*predecessor)?.clone();
        for statement in &predecessor_block.statements {
            state.transfer_statement(statement);
        }
        let value = match values.query_place(
            place,
            &state,
            induction_domains,
            location,
            block,
            function,
            objects,
            analyses.alias(),
            analyses.memory(),
            analyses.dom(),
        ) {
            SmallObjectValueQuery::Constant(value) => value,
            SmallObjectValueQuery::Dynamic
            | SmallObjectValueQuery::NotTracked
            | SmallObjectValueQuery::Clobbered
            | SmallObjectValueQuery::UnknownDomain => return None,
        };
        incoming.push((*predecessor, value));
    }

    // PERF: Every existing predecessor must supply a constant. Besides
    // replacing the join load on all paths, this avoids moving a residual
    // dynamic load before address locals defined in the join block.
    Some(Materialization::Incoming(incoming))
}

fn induction_domains_by_block(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
) -> BTreeMap<BasicBlockId, BTreeMap<LocalId, (i32, i32)>> {
    let mut result = BTreeMap::<BasicBlockId, BTreeMap<LocalId, (i32, i32)>>::new();
    let controls = analyses
        .loops()
        .loops
        .iter()
        .filter_map(|natural_loop| {
            analyses
                .exact_forward_lt_loop(function, natural_loop)
                .map(|control| (natural_loop, control))
        })
        .collect::<Vec<_>>();
    for (natural_loop, control) in &controls {
        if control.step != 1 {
            continue;
        }
        // PERF: A split phase begins at the exact exit value of its adjacent
        // zero-based prefix. Reusing that proven domain lets table-value
        // materialization see both phases without widening the SCEV model.
        let start = match &control.start {
            ScevValue::ConstI32(start) if *start >= 0 => Some(*start),
            ScevValue::ConstI32(_) | ScevValue::Local(_) | ScevValue::Unknown => {
                controls.iter().find_map(|(_, prefix)| {
                    if prefix.induction == control.induction
                        && prefix.has_zero_start_unit_step()
                        && prefix.exit == control.preheader
                    {
                        range_constant_operand(analyses, prefix.header, &prefix.bound)
                            .map(|bound| bound.max(0))
                    } else {
                        None
                    }
                })
            }
        };
        let Some(start) = start else {
            continue;
        };
        let bound = operand_const_i32(&control.bound).or_else(|| {
            let state = analyses.range().in_state(control.header)?;
            match state.operand_fact(&control.bound) {
                IntRangeFact::Range { min, max } if min == max => Some(min),
                IntRangeFact::Range { .. } | IntRangeFact::Unknown => None,
            }
        });
        let Some(max) = bound.and_then(|bound| bound.checked_sub(1)) else {
            continue;
        };
        if max < start {
            continue;
        }
        for block in &natural_loop.blocks {
            result
                .entry(*block)
                .or_default()
                .entry(control.induction)
                .and_modify(|domain| {
                    domain.0 = domain.0.max(start);
                    domain.1 = domain.1.min(max);
                })
                .or_insert((start, max));
        }
    }
    result
}

fn range_constant_operand(
    analyses: &AnalysisSnapshot,
    block: BasicBlockId,
    operand: &Operand,
) -> Option<i32> {
    operand_const_i32(operand).or_else(|| {
        let state = analyses.range().in_state(block)?;
        match state.operand_fact(operand) {
            IntRangeFact::Range { min, max } if min == max => Some(min),
            IntRangeFact::Range { .. } | IntRangeFact::Unknown => None,
        }
    })
}

fn apply_plans(
    function: &mut MirFunction,
    plans: Vec<LoadPlan>,
    counters: &mut PassCounters,
) -> Result<bool, CompileError> {
    let mut by_statement = BTreeMap::<BasicBlockId, BTreeMap<usize, Vec<PreparedPlan>>>::new();
    let mut added_locals = false;
    for plan in plans {
        let direct_destination = direct_load_destination(function, &plan);
        let local = direct_destination.unwrap_or_else(|| {
            added_locals = true;
            function.push_temp(MirType::I32)
        });
        if let Materialization::Incoming(incoming) = &plan.materialization {
            for (predecessor, value) in incoming {
                function
                    .blocks
                    .get_mut(*predecessor)
                    .ok_or_else(|| {
                        CompileError::new("internal error: missing domain-partition predecessor")
                    })?
                    .statements
                    .push(assign_i32_const(local, *value));
            }
        }
        by_statement
            .entry(plan.block)
            .or_default()
            .entry(plan.statement)
            .or_default()
            .push(PreparedPlan {
                plan,
                local,
                direct_destination: direct_destination.is_some(),
            });
    }

    for (block_id, statements) in by_statement {
        let block = function.blocks.get_mut(block_id).ok_or_else(|| {
            CompileError::new("internal error: missing domain-partition use block")
        })?;
        for (statement_index, plans) in statements.into_iter().rev() {
            if plans.iter().any(|plan| plan.direct_destination) {
                let [prepared] = plans.as_slice() else {
                    return Err(CompileError::new(
                        "internal error: direct domain load shared one statement",
                    ));
                };
                let replacement = match &prepared.plan.materialization {
                    Materialization::Local(value) => Some(assign_i32_const(prepared.local, *value)),
                    Materialization::Incoming(_) => None,
                };
                if let Some(replacement) = replacement {
                    let statement = block.statements.get_mut(statement_index).ok_or_else(|| {
                        CompileError::new("internal error: missing direct domain load statement")
                    })?;
                    *statement = replacement;
                } else {
                    if statement_index >= block.statements.len() {
                        return Err(CompileError::new(
                            "internal error: missing direct domain load statement",
                        ));
                    }
                    block.statements.remove(statement_index);
                }
                counters.inc("loads_materialized");
                counters.inc("direct_destinations_reused");
                continue;
            }

            let mut replacements = Vec::with_capacity(plans.len());
            let mut local_materializations = Vec::new();
            for prepared in plans {
                if let Materialization::Local(value) = prepared.plan.materialization {
                    local_materializations.push(assign_i32_const(prepared.local, value));
                }
                replacements.push(AppliedReplacement {
                    place: prepared.plan.place,
                    kind: prepared.plan.kind,
                    local: prepared.local,
                });
            }
            let statement = block.statements.get_mut(statement_index).ok_or_else(|| {
                CompileError::new("internal error: missing domain-partition statement")
            })?;
            map_statement_copy_loads(statement, &mut |place, kind| {
                let index = replacements.iter().position(|replacement| {
                    replacement.place == *place && replacement.kind == kind
                })?;
                Some(replacements.remove(index).local)
            });
            if !replacements.is_empty() {
                return Err(CompileError::new(
                    "internal error: domain-partition load replacement was not applied",
                ));
            }
            block
                .statements
                .splice(statement_index..statement_index, local_materializations);
            counters.inc("loads_materialized");
        }
    }
    Ok(added_locals)
}

fn direct_load_destination(function: &MirFunction, plan: &LoadPlan) -> Option<LocalId> {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = function
        .blocks
        .get(plan.block)?
        .statements
        .get(plan.statement)?
    else {
        return None;
    };
    (*rvalue == load_rvalue(&plan.place, plan.kind)).then_some(*local)
}

fn load_rvalue(place: &Place, kind: CopyLoadKind) -> Rvalue {
    match kind {
        CopyLoadKind::OperandCopy => Rvalue::Use(Operand::Copy(Box::new(place.clone()))),
        CopyLoadKind::ExplicitLoad => Rvalue::Load(place.clone()),
    }
}
