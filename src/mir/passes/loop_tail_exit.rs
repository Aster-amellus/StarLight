use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::expr::copied_local as operand_local;
use crate::mir::core::loop_facts::{LoopExitFacts, LoopValueContract};
use crate::mir::core::loop_shape::{
    CountedLoop, LoopConditionForm, LoopSimplifyForm, analyze_counted_loop,
};
use crate::mir::core::scalar_transfer::ScalarReplayPolicy;
use crate::mir::core::visit::{LocalAccessCounts, reaching_local_rvalue, rvalue_reads_memory};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, Operand, Place,
    Rvalue, Statement, Terminator,
};

pub struct LoopTailExit;

impl MirPass for LoopTailExit {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("loop-tail-exit", "STARLIGHT_DISABLE_LOOP_TAIL_EXIT")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(self.info(), AnalysisUsage::scev_loops()).run(
            program,
            ctx,
            |function, analyses, counters| optimize_function(function, analyses, counters),
        )
    }
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut exit_facts = None;
    let local_counts = LocalAccessCounts::analyze(function);
    let tail_analyses = TailExitAnalyses {
        cfg: analyses.cfg(),
        scev: analyses.scev(),
        local_counts: &local_counts,
    };
    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
        if let Some(rewrite) = find_tail_exit_rewrite(
            function,
            &tail_analyses,
            natural_loop,
            &loop_blocks,
            &mut exit_facts,
        ) {
            apply_rewrite(function, rewrite)?;
            counters.inc("rewrites");
            return Ok(ChangeSet::cfg());
        }
    }

    Ok(ChangeSet::none())
}

#[derive(Debug, Clone, Copy)]
struct TailExitRewrite {
    guard: BasicBlockId,
    skip_was_true: bool,
    exit: BasicBlockId,
}

struct TailExitAnalyses<'a> {
    cfg: &'a Cfg,
    scev: &'a ScevAnalysis,
    local_counts: &'a LocalAccessCounts,
}

fn find_tail_exit_rewrite(
    function: &MirFunction,
    analyses: &TailExitAnalyses<'_>,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    exit_facts: &mut Option<LoopExitFacts>,
) -> Option<TailExitRewrite> {
    let form = LoopSimplifyForm::analyze(function, analyses.cfg, natural_loop)?;
    let counted = analyze_counted_loop(function, analyses.cfg, natural_loop, analyses.scev)?;
    let bound = operand_local(&counted.bound)?;
    if counted.step != 1 || !counted.has_forward_lt_guard() {
        return None;
    }

    for block_id in &natural_loop.blocks {
        let block = function.blocks.get(*block_id)?;
        let Some(guard) = monotone_tail_guard(block, loop_blocks) else {
            continue;
        };
        if *block_id != counted.body
            || guard.induction != counted.induction
            || guard.induction == guard.invariant
        {
            continue;
        }
        let Some(skip_path) = analyze_skip_path(
            function,
            loop_blocks,
            guard.skip_target,
            counted.header,
            counted.latch,
        ) else {
            continue;
        };
        if skip_path.contains(&guard.invariant) || skip_path.contains(&bound) {
            continue;
        }
        let facts = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg);
        let values = facts
            .contract(function, form.region(), form.header())
            .ok()?;
        // The shortened tail may omit definitions only when the loop-closed
        // boundary proves they are neither exit outputs nor address-exposed.
        if skip_path
            .iter()
            .any(|local| values.is_observable_at(*local, counted.exit))
        {
            continue;
        }
        let Some(()) = strict_tail_shape(
            function,
            analyses.local_counts,
            &values,
            *block_id,
            guard,
            &counted,
            bound,
        ) else {
            continue;
        };
        // The redirect relies on the header's `iv < bound` check dominating
        // every guard execution. A second edge into the guard would bypass
        // that range proof and could increment a wrapping induction value.
        let guard_predecessors = analyses.cfg.predecessors(*block_id);
        if guard_predecessors.len() != 1 || guard_predecessors[0] != counted.header {
            continue;
        }

        return Some(TailExitRewrite {
            guard: *block_id,
            skip_was_true: guard.skip_was_true,
            exit: counted.exit,
        });
    }

    None
}

#[derive(Debug, Clone, Copy)]
struct TailGuard {
    induction: LocalId,
    invariant: LocalId,
    skip_target: BasicBlockId,
    body_target: BasicBlockId,
    skip_was_true: bool,
}

fn monotone_tail_guard(
    block: &BasicBlock,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Option<TailGuard> {
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    if !loop_blocks.contains(true_target) {
        return None;
    }
    let (MirBinaryOp::Lt, lhs, rhs) = local_comparison_for_discriminant(block, discr)? else {
        return None;
    };
    Some(TailGuard {
        induction: rhs,
        invariant: lhs,
        skip_target: *true_target,
        body_target: *false_target,
        skip_was_true: true,
    })
}

fn strict_tail_shape(
    function: &MirFunction,
    local_counts: &LocalAccessCounts,
    values: &LoopValueContract,
    guard_id: BasicBlockId,
    guard: TailGuard,
    counted: &CountedLoop,
    bound: LocalId,
) -> Option<()> {
    let header = function.blocks.get(counted.header)?;
    (counted.body == guard_id
        && counted.condition_form == LoopConditionForm::Direct
        && counted.comparison != counted.induction
        && counted.comparison != bound
        // Redirecting the proven-empty tail bypasses the final header test.
        // The original loop writes false to its comparison local immediately
        // before taking this exit, so that definition must not be observable
        // either directly or through an exposed address.
        && !values.is_observable_at(counted.comparison, counted.exit)
        && header
            .statements
            .iter()
            .enumerate()
            .all(|(index, statement)| {
                index == counted.comparison_statement
                    || unobservable_pure_local_assignment(statement, local_counts, values)
            }))
    .then_some(())?;

    let guard_block = function.blocks.get(guard_id)?;
    let Terminator::SwitchBool {
        discr: guard_discr,
        false_target: body_target,
        true_target: skip_target,
    } = &guard_block.terminator
    else {
        return None;
    };
    if *body_target != guard.body_target || *skip_target != guard.skip_target {
        return None;
    }
    strict_local_comparison(
        guard_block,
        guard_discr,
        MirBinaryOp::Lt,
        guard.invariant,
        guard.induction,
        local_counts,
        values,
    )?;

    Some(())
}

fn strict_local_comparison(
    block: &BasicBlock,
    discr: &Operand,
    expected_op: MirBinaryOp,
    expected_lhs: LocalId,
    expected_rhs: LocalId,
    local_counts: &LocalAccessCounts,
    values: &LoopValueContract,
) -> Option<()> {
    let condition = operand_local(discr)?;
    let (statement_index, rvalue) =
        reaching_local_rvalue(block, condition, block.statements.len())?;
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    (condition != expected_lhs
        && condition != expected_rhs
        && *op == expected_op
        && operand_local(lhs) == Some(expected_lhs)
        && operand_local(rhs) == Some(expected_rhs)
        && block
            .statements
            .iter()
            .enumerate()
            .all(|(index, statement)| {
                index == statement_index
                    || unobservable_pure_local_assignment(statement, local_counts, values)
            }))
    .then_some(())
}

fn unobservable_pure_local_assignment(
    statement: &Statement,
    local_counts: &LocalAccessCounts,
    values: &LoopValueContract,
) -> bool {
    let Some((destination, _)) = pure_local_assignment(statement) else {
        return false;
    };
    local_counts.is_single_def_unused(destination) && !values.is_address_exposed(destination)
}

fn analyze_skip_path(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    start: BasicBlockId,
    stop: BasicBlockId,
    required: BasicBlockId,
) -> Option<HashSet<LocalId>> {
    let mut cursor = start;
    let mut seen = HashSet::new();
    let mut assigned = HashSet::new();

    while cursor != stop {
        if !loop_blocks.contains(&cursor) || !seen.insert(cursor) {
            return None;
        }
        let block = function.blocks.get(cursor)?;
        for statement in &block.statements {
            let (local, _) = pure_local_assignment(statement)?;
            assigned.insert(local);
        }
        let Terminator::Goto(next) = block.terminator else {
            return None;
        };
        cursor = next;
    }

    // CountedLoop's SCEV recurrence has one loop-local induction definition
    // in its latch. Requiring this pure path to cross that latch proves the
    // unit update without reconstructing another private recurrence model.
    seen.contains(&required).then_some(assigned)
}

fn pure_local_assignment(statement: &Statement) -> Option<(LocalId, &Rvalue)> {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return None;
    };
    rvalue_is_skip_pure(rvalue).then_some((*local, rvalue))
}

fn rvalue_is_skip_pure(rvalue: &Rvalue) -> bool {
    !rvalue_reads_memory(rvalue) && ScalarReplayPolicy::LocalOrAddress.accepts_rvalue(rvalue)
}

fn local_comparison_for_discriminant(
    block: &BasicBlock,
    discr: &Operand,
) -> Option<(MirBinaryOp, LocalId, LocalId)> {
    let discr_local = operand_local(discr)?;
    let (_, rvalue) = reaching_local_rvalue(block, discr_local, block.statements.len())?;
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    Some((*op, operand_local(lhs)?, operand_local(rhs)?))
}

fn apply_rewrite(function: &mut MirFunction, rewrite: TailExitRewrite) -> Result<(), CompileError> {
    apply_redirect(function, rewrite.guard, rewrite.skip_was_true, rewrite.exit)
}

fn apply_redirect(
    function: &mut MirFunction,
    guard: BasicBlockId,
    skip_was_true: bool,
    exit: BasicBlockId,
) -> Result<(), CompileError> {
    let block = function
        .blocks
        .get_mut(guard)
        .ok_or_else(|| CompileError::new("internal error: invalid loop tail guard"))?;
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &mut block.terminator
    else {
        return Err(CompileError::new(
            "internal error: loop tail guard is not a bool switch",
        ));
    };
    if skip_was_true {
        *true_target = exit;
    } else {
        *false_target = exit;
    }
    Ok(())
}
