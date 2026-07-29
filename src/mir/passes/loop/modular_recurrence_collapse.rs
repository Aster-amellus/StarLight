use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::Cfg;
use crate::mir::analysis::range::IntRangeFact;
use crate::mir::analysis::scev::{ScevModRec, ScevValue};
use crate::mir::core::cfg::terminator_edges;
use crate::mir::core::expr::{
    assign_copy, assign_i32_binary, assign_i32_const, assigned_copy, const_i32,
    copied_local as operand_local, copy_local,
};
use crate::mir::core::loop_facts::{LoopExitFacts, LoopRegion};
use crate::mir::core::loop_shape::{CountedLoop, LoopConditionForm};
use crate::mir::core::visit::LocalAccessCounts;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType, Place,
    Statement, Terminator,
};

/// Collapses a bounded, side-effect-free modular recurrence after its exact
/// first iteration.
///
/// The first update is deliberately retained because SysY i32 addition wraps:
/// `(x + C) % D` is not generally interchangeable with `(x + n*C) % D` for an
/// arbitrary incoming `x`. After the first positive-modulus remainder, the
/// accepted bounds prove that all remaining additions are non-wrapping and may
/// be summarized by one multiply, add, and remainder.
pub struct LoopModularRecurrenceCollapse;

const MIN_MAX_REMAINING_ITERATIONS: i64 = 4;

impl MirPass for LoopModularRecurrenceCollapse {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-modular-recurrence-collapse",
            "STARLIGHT_DISABLE_LOOP_MODULAR_RECURRENCE_COLLAPSE",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let usage = AnalysisUsage {
            range: true,
            ..AnalysisUsage::scev_loops()
        };
        FunctionPassDriver::new(self.info(), usage).run(program, ctx, optimize_function)
    }
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut exit_facts = None;
    let local_counts = LocalAccessCounts::analyze(function);
    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");

        let Some(latch) = natural_loop.unique_latch() else {
            counters.reject(CollapseReject::MultipleLatches);
            continue;
        };
        let Some(control) = analyses.counted_loop(function, natural_loop) else {
            continue;
        };
        let Some(shape) = analyses
            .scev()
            .loop_modular_recs(function, latch)
            .into_iter()
            .find_map(|recurrence| discover_shape(function, &control, &recurrence, &local_counts))
        else {
            continue;
        };
        counters.inc("candidates_seen");

        match prove_rewrite(function, analyses, shape, &mut exit_facts) {
            Ok(rewrite) => {
                let repair_count = usize::from(rewrite.live_remainder)
                    + usize::from(rewrite.live_induction)
                    + usize::from(rewrite.live_next_induction)
                    + usize::from(rewrite.live_condition);
                apply_rewrite(function, rewrite)?;
                counters.inc("collapsed_loops");
                counters.inc("eliminated_backedges");
                counters.add("live_out_repairs", repair_count);
                // The snapshot describes the old CFG. Stop after one rewrite
                // rather than consume stale loop or dominance information.
                return Ok(ChangeSet::cfg());
            }
            Err(reason) => counters.reject(reason),
        }
    }

    Ok(ChangeSet::none())
}

#[derive(Debug, Clone)]
struct RecurrenceShape {
    header: BasicBlockId,
    exit: BasicBlockId,
    add_temp: LocalId,
    remainder_temp: LocalId,
    recurrence: LocalId,
    next_induction: LocalId,
    induction: LocalId,
    condition: LocalId,
    limit: LocalId,
    increment: i32,
    divisor: i32,
}

fn discover_shape(
    function: &MirFunction,
    control: &CountedLoop,
    recurrence: &ScevModRec,
    local_counts: &LocalAccessCounts,
) -> Option<RecurrenceShape> {
    if control.header != control.latch
        || control.body != control.header
        || control.step != 1
        || control.original_predicate != MirBinaryOp::Lt
        || !control.induction_on_lhs
        || !control.body_on_true
        || control.condition_form != LoopConditionForm::Direct
        || !control.guard_suffix_is_exact
        || control.comparison != control.condition
        || control
            .induction_update_statements
            .iter()
            .any(|index| *index >= control.comparison_statement)
    {
        return None;
    }

    let block = function.blocks.get(control.header)?;
    let next_induction = control
        .induction_update_statements
        .first()
        .and_then(|index| block.statements.get(*index))
        .and_then(|statement| {
            let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            else {
                return None;
            };
            Some(*local)
        })?;
    let covered = recurrence
        .update_statements
        .iter()
        .chain(&control.induction_update_statements)
        .copied()
        .chain(std::iter::once(control.comparison_statement))
        .collect::<HashSet<_>>();
    if covered.iter().any(|index| *index >= block.statements.len()) {
        return None;
    }
    if !block
        .statements
        .iter()
        .enumerate()
        .filter(|(index, _)| !covered.contains(index))
        .all(|(_, statement)| {
            assigned_copy(statement).is_some_and(|(destination, _)| {
                local_counts.definition_count(destination) == 1
                    && local_counts.use_count(destination) == 0
            })
        })
    {
        return None;
    }
    let limit = operand_local(&control.bound)?;

    Some(RecurrenceShape {
        header: control.header,
        exit: control.exit,
        add_temp: recurrence.pre_remainder,
        remainder_temp: recurrence.remainder,
        recurrence: recurrence.local,
        next_induction,
        induction: control.induction,
        condition: control.condition,
        limit,
        increment: recurrence.increment,
        divisor: recurrence.modulus,
    })
}

#[derive(Debug, Clone)]
struct CollapseRewrite {
    shape: RecurrenceShape,
    live_remainder: bool,
    live_induction: bool,
    live_next_induction: bool,
    live_condition: bool,
}

fn prove_rewrite(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    shape: RecurrenceShape,
    exit_facts: &mut Option<LoopExitFacts>,
) -> Result<CollapseRewrite, CollapseReject> {
    // For a self-edge the executable loop body is exactly the header. Derive
    // its outside predecessor directly instead of relying on the natural-loop
    // predecessor closure, which is intentionally geared toward split latches.
    let entry_predecessor =
        unique_self_loop_entry_predecessor(function, analyses.cfg(), shape.header)
            .ok_or(CollapseReject::MissingPreheader)?;
    if !analyses.dom().dominates(entry_predecessor, shape.header) {
        return Err(CollapseReject::MissingPreheader);
    }
    let locals = [
        shape.add_temp,
        shape.remainder_temp,
        shape.recurrence,
        shape.next_induction,
        shape.induction,
        shape.condition,
        shape.limit,
    ];
    if locals.iter().copied().collect::<HashSet<_>>().len() != locals.len()
        || locals.iter().any(|local| {
            function
                .locals
                .get(*local)
                .is_none_or(|decl| decl.ty != MirType::I32)
        })
    {
        return Err(CollapseReject::UnsupportedLocals);
    }
    let exit_facts = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg());
    let region = LoopRegion::analyze(function, analyses.cfg(), [shape.header])
        .ok_or(CollapseReject::UnsupportedLocals)?;
    let contract = exit_facts
        .contract(function, &region, shape.header)
        .map_err(|_| CollapseReject::UnsupportedLocals)?;
    if locals
        .iter()
        .any(|local| contract.is_address_exposed(*local))
    {
        return Err(CollapseReject::AddressTaken);
    }

    if shape.increment <= 0 || shape.divisor <= 1 || shape.increment >= shape.divisor {
        return Err(CollapseReject::ConstantDomain);
    }

    let add_rec = analyses
        .scev()
        .add_rec(shape.header, shape.induction)
        .ok_or(CollapseReject::UnknownStart)?;
    let ScevValue::ConstI32(start) = add_rec.start else {
        return Err(CollapseReject::UnknownStart);
    };
    let start_definition = add_rec
        .start_definition
        .ok_or(CollapseReject::UnknownStart)?;
    if start < 0 {
        return Err(CollapseReject::UnknownStart);
    }
    // Dominance proves the first entry is initialized. For an enclosing loop,
    // additionally prove every path from this recurrence back to its preheader
    // crosses the same initialization block; otherwise a later dynamic entry
    // could inherit an unbounded induction value.
    if block_reachable_avoiding(
        analyses.cfg(),
        shape.header,
        entry_predecessor,
        start_definition,
    ) {
        return Err(CollapseReject::Reentry);
    }
    let first_next = start.checked_add(1).ok_or(CollapseReject::OverflowRisk)?;

    let IntRangeFact::Range {
        max: upper_bound, ..
    } = analyses
        .range()
        .in_state(shape.header)
        .map(|state| state.operand_fact(&copy_local(shape.limit)))
        .unwrap_or(IntRangeFact::Unknown)
    else {
        return Err(CollapseReject::UnknownBound);
    };

    let max_remaining = i64::from(upper_bound) - i64::from(first_next);
    if max_remaining < MIN_MAX_REMAINING_ITERATIONS {
        return Err(CollapseReject::InsufficientTrips);
    }

    let divisor = i64::from(shape.divisor);
    let increment = i64::from(shape.increment);
    let max_delta = max_remaining
        .checked_mul(increment)
        .ok_or(CollapseReject::OverflowRisk)?;
    let first_remainder_bound = divisor - 1;
    let per_step_max = first_remainder_bound
        .checked_add(increment)
        .ok_or(CollapseReject::OverflowRisk)?;
    let aggregate_max = first_remainder_bound
        .checked_add(max_delta)
        .ok_or(CollapseReject::OverflowRisk)?;

    // These checks are the legality boundary: every arithmetic instruction in
    // the summary uses MIR's wrapping i32 operators, so equivalence requires
    // proving that the mathematical intermediate is representable in i32.
    if max_remaining > i64::from(i32::MAX)
        || max_delta > i64::from(i32::MAX)
        || per_step_max > i64::from(i32::MAX)
        || aggregate_max > i64::from(i32::MAX)
    {
        return Err(CollapseReject::OverflowRisk);
    }

    // The pre-remainder add from the final original iteration is not uniquely
    // recoverable from the final remainder. Other loop-defined values have an
    // exact closed form and are repaired only when the exit actually reads them.
    if contract.is_observable_at(shape.add_temp, shape.exit) {
        return Err(CollapseReject::LiveAddTemp);
    }

    let live_remainder = contract.is_output_at(shape.remainder_temp, shape.exit);
    let live_induction = contract.is_output_at(shape.induction, shape.exit);
    let live_next_induction = shape.next_induction != shape.induction
        && contract.is_output_at(shape.next_induction, shape.exit);
    let live_condition = contract.is_output_at(shape.condition, shape.exit);
    Ok(CollapseRewrite {
        shape,
        live_remainder,
        live_induction,
        live_next_induction,
        live_condition,
    })
}

fn block_reachable_avoiding(
    cfg: &Cfg,
    start: BasicBlockId,
    target: BasicBlockId,
    avoided: BasicBlockId,
) -> bool {
    let mut stack = cfg.successors(start).to_vec();
    let mut seen = HashSet::new();
    while let Some(block) = stack.pop() {
        if block == avoided {
            continue;
        }
        if block == target {
            return true;
        }
        if seen.insert(block) {
            stack.extend_from_slice(cfg.successors(block));
        }
    }
    false
}

fn unique_self_loop_entry_predecessor(
    function: &MirFunction,
    cfg: &Cfg,
    header: BasicBlockId,
) -> Option<BasicBlockId> {
    let outside = cfg
        .predecessors(header)
        .iter()
        .copied()
        .filter(|predecessor| *predecessor != header)
        .collect::<Vec<_>>();
    let [preheader] = outside.as_slice() else {
        return None;
    };
    let block = function.blocks.get(*preheader)?;
    // PERF: Guard peeling can leave the exact zero-trip test on the unique
    // incoming edge. The closed form only replaces a true backedge after the
    // first body update, so requiring an unconditional goto here loses the
    // same proven recurrence without adding a legality fact. Calls remain
    // excluded, and exactly one edge may enter the self-loop.
    let supported_entry_terminator = matches!(
        block.terminator,
        Terminator::Goto(_) | Terminator::SwitchBool { .. } | Terminator::SwitchInt { .. }
    );
    let entry_edges = terminator_edges(*preheader, &block.terminator)
        .into_iter()
        .filter(|edge| edge.to == header)
        .count();
    (supported_entry_terminator && entry_edges == 1).then_some(*preheader)
}

fn apply_rewrite(function: &mut MirFunction, rewrite: CollapseRewrite) -> Result<(), CompileError> {
    let shape = rewrite.shape;
    let summary = function.blocks.next_id();
    let Some(header) = function.blocks.get(shape.header) else {
        return Err(CompileError::new(
            "internal error: missing modular recurrence header during rewrite",
        ));
    };
    if !matches!(
        header.terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == shape.exit && true_target == shape.header
    ) {
        return Err(CompileError::new(
            "internal error: modular recurrence CFG changed before rewrite",
        ));
    }

    let mut statements = vec![
        assign_i32_binary(
            shape.add_temp,
            MirBinaryOp::Sub,
            copy_local(shape.limit),
            copy_local(shape.next_induction),
        ),
        assign_i32_binary(
            shape.add_temp,
            MirBinaryOp::Mul,
            copy_local(shape.add_temp),
            const_i32(shape.increment),
        ),
        assign_i32_binary(
            shape.add_temp,
            MirBinaryOp::Add,
            copy_local(shape.recurrence),
            copy_local(shape.add_temp),
        ),
        assign_i32_binary(
            shape.recurrence,
            MirBinaryOp::Rem,
            copy_local(shape.add_temp),
            const_i32(shape.divisor),
        ),
    ];
    if rewrite.live_remainder {
        statements.push(assign_copy(shape.remainder_temp, shape.recurrence));
    }
    if rewrite.live_induction {
        statements.push(assign_copy(shape.induction, shape.limit));
    }
    if rewrite.live_next_induction {
        statements.push(assign_copy(shape.next_induction, shape.limit));
    }
    if rewrite.live_condition {
        statements.push(assign_i32_const(shape.condition, 0));
    }

    // PERF: A profitable candidate replaces every post-first backedge with a
    // fixed four-assignment summary, adds no local, and keeps the scratch live
    // range inside this block. The checked bound above is the cost/overflow
    // gate; preserving the first update keeps arbitrary incoming i32 semantics.
    let Some(header) = function.blocks.get_mut(shape.header) else {
        return Err(CompileError::new(
            "internal error: missing modular recurrence header during rewrite",
        ));
    };
    let Terminator::SwitchBool { true_target, .. } = &mut header.terminator else {
        return Err(CompileError::new(
            "internal error: modular recurrence header is no longer a switch",
        ));
    };
    *true_target = summary;

    // `Arena::push` returns the `next_id()` captured above by construction.
    // No fallible step remains after the header edge is changed.
    let _inserted = function
        .blocks
        .push(BasicBlock::goto(statements, shape.exit));
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum CollapseReject {
    MultipleLatches,
    MissingPreheader,
    Reentry,
    UnsupportedLocals,
    ConstantDomain,
    UnknownStart,
    UnknownBound,
    AddressTaken,
    InsufficientTrips,
    OverflowRisk,
    LiveAddTemp,
}

impl RejectReason for CollapseReject {
    fn class(self) -> RejectClass {
        match self {
            Self::InsufficientTrips => RejectClass::Profitability,
            Self::MultipleLatches
            | Self::MissingPreheader
            | Self::Reentry
            | Self::UnsupportedLocals
            | Self::ConstantDomain
            | Self::UnknownStart
            | Self::UnknownBound
            | Self::AddressTaken
            | Self::OverflowRisk
            | Self::LiveAddTemp => RejectClass::Capability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::MultipleLatches => "rejected_multiple_latches",
            Self::MissingPreheader => "rejected_preheader",
            Self::Reentry => "rejected_reentry",
            Self::UnsupportedLocals => "rejected_locals",
            Self::ConstantDomain => "rejected_constant_domain",
            Self::UnknownStart => "rejected_start",
            Self::UnknownBound => "rejected_bound",
            Self::AddressTaken => "rejected_address_taken",
            Self::InsufficientTrips => "rejected_insufficient_trips",
            Self::OverflowRisk => "rejected_overflow",
            Self::LiveAddTemp => "rejected_live_add_temp",
        }
    }
}
