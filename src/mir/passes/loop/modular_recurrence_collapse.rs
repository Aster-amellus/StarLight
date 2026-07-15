use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::cfg::terminator_edges;
use crate::mir::core::expr::place_root_local;
use crate::mir::core::visit::{
    statement_defines_local, statement_reads_local, terminator_reads_local,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType, Operand,
    Place, Rvalue, Statement, Terminator,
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

const MAX_DEFINITION_DEPTH: usize = 6;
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
        FunctionPassDriver::new(self.info(), AnalysisUsage::loops()).run(
            program,
            ctx,
            optimize_function,
        )
    }
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut seen_headers = HashSet::new();

    for natural_loop in &analyses.loops().loops {
        if !seen_headers.insert(natural_loop.header) {
            continue;
        }
        counters.inc("loops_seen");

        let Some(shape) = discover_shape(function, natural_loop) else {
            continue;
        };
        counters.inc("candidates_seen");

        let loops_with_header = analyses
            .loops()
            .loops
            .iter()
            .filter(|candidate| candidate.header == natural_loop.header)
            .count();
        if loops_with_header != 1 {
            counters.reject(CollapseReject::MultipleLatches);
            continue;
        }

        match prove_rewrite(function, analyses, shape) {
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

#[derive(Debug, Clone, Copy)]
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

fn discover_shape(function: &MirFunction, natural_loop: &NaturalLoop) -> Option<RecurrenceShape> {
    if natural_loop.header != natural_loop.latch {
        return None;
    }

    let block = function.blocks.get(natural_loop.header)?;
    let [
        add,
        remainder,
        recurrence_copy,
        next,
        induction_copy,
        compare,
    ] = block.statements.as_slice()
    else {
        return None;
    };

    let (add_temp, recurrence, increment) = local_add_constant(add)?;
    let (remainder_temp, dividend, divisor) = local_rem_constant(remainder)?;
    if dividend != add_temp {
        return None;
    }
    let (recurrence_dst, recurrence_src) = local_copy(recurrence_copy)?;
    if recurrence_dst != recurrence || recurrence_src != remainder_temp {
        return None;
    }

    let (next_induction, induction, step) = local_add_constant(next)?;
    if step != 1 {
        return None;
    }
    let (induction_dst, induction_src) = local_copy(induction_copy)?;
    if induction_dst != induction || induction_src != next_induction {
        return None;
    }

    let (condition, compared_induction, limit) = local_less_than(compare)?;
    // Canonicalization may compare either the fresh temp or the induction
    // local written from that temp by the immediately preceding statement.
    if compared_induction != next_induction && compared_induction != induction {
        return None;
    }

    let Terminator::SwitchBool {
        discr,
        false_target: exit,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    if operand_local(discr) != Some(condition)
        || *true_target != natural_loop.header
        || *exit == natural_loop.header
    {
        return None;
    }

    Some(RecurrenceShape {
        header: natural_loop.header,
        exit: *exit,
        add_temp,
        remainder_temp,
        recurrence,
        next_induction,
        induction,
        condition,
        limit,
        increment,
        divisor,
    })
}

fn local_add_constant(statement: &Statement) -> Option<(LocalId, LocalId, i32)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };

    if let (Some(local), Some(constant)) = (operand_local(lhs), operand_i32(rhs)) {
        Some((*destination, local, constant))
    } else if let (Some(constant), Some(local)) = (operand_i32(lhs), operand_local(rhs)) {
        Some((*destination, local, constant))
    } else {
        None
    }
}

fn local_rem_constant(statement: &Statement) -> Option<(LocalId, LocalId, i32)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Rem,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    Some((*destination, operand_local(lhs)?, operand_i32(rhs)?))
}

fn local_copy(statement: &Statement) -> Option<(LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue: Rvalue::Use(source),
    } = statement
    else {
        return None;
    };
    Some((*destination, operand_local(source)?))
}

fn local_less_than(statement: &Statement) -> Option<(LocalId, LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    Some((*destination, operand_local(lhs)?, operand_local(rhs)?))
}

#[derive(Debug, Clone, Copy)]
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
    if locals
        .iter()
        .any(|local| local_address_is_taken(function, *local))
    {
        return Err(CollapseReject::AddressTaken);
    }

    if shape.increment <= 0 || shape.divisor <= 1 || shape.increment >= shape.divisor {
        return Err(CollapseReject::ConstantDomain);
    }

    let loop_blocks = HashSet::from([shape.header]);
    let entry_trace = EntryDefinitionTrace {
        function,
        analyses,
        loop_blocks: &loop_blocks,
        header: shape.header,
    };
    let (start_definition, _) = entry_trace
        .definition(shape.induction)
        .ok_or(CollapseReject::UnknownStart)?;
    let start = entry_trace
        .constant(shape.induction)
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

    if local_defined_in_blocks(function, &loop_blocks, shape.limit) {
        return Err(CollapseReject::UnknownBound);
    }
    let upper_bound = entry_trace
        .upper_bound(shape.limit)
        .ok_or(CollapseReject::UnknownBound)?;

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
    if local_read_before_def_from(function, shape.exit, shape.add_temp) {
        return Err(CollapseReject::LiveAddTemp);
    }

    Ok(CollapseRewrite {
        shape,
        live_remainder: local_read_before_def_from(function, shape.exit, shape.remainder_temp),
        live_induction: local_read_before_def_from(function, shape.exit, shape.induction),
        live_next_induction: local_read_before_def_from(function, shape.exit, shape.next_induction),
        live_condition: local_read_before_def_from(function, shape.exit, shape.condition),
    })
}

struct EntryDefinitionTrace<'a> {
    function: &'a MirFunction,
    analyses: &'a AnalysisSnapshot,
    loop_blocks: &'a HashSet<BasicBlockId>,
    header: BasicBlockId,
}

impl EntryDefinitionTrace<'_> {
    fn definition(&self, local: LocalId) -> Option<(BasicBlockId, &Rvalue)> {
        unique_dominating_outside_rvalue(
            self.function,
            self.analyses,
            self.loop_blocks,
            self.header,
            local,
        )
    }

    fn constant(&self, local: LocalId) -> Option<i32> {
        let mut seen = HashSet::new();
        self.constant_inner(local, local, &mut seen, 0)
    }

    fn constant_inner(
        &self,
        root: LocalId,
        local: LocalId,
        seen: &mut HashSet<LocalId>,
        depth: usize,
    ) -> Option<i32> {
        if depth > MAX_DEFINITION_DEPTH
            || !seen.insert(local)
            || local_address_is_taken(self.function, local)
            || (local != root && local_defined_in_blocks(self.function, self.loop_blocks, local))
        {
            return None;
        }
        let (_, rvalue) = self.definition(local)?;
        match rvalue {
            Rvalue::Use(Operand::Const(ConstValue::I32(value))) => Some(*value),
            Rvalue::Use(source) => {
                self.constant_inner(root, operand_local(source)?, seen, depth + 1)
            }
            Rvalue::Unary { .. }
            | Rvalue::Binary { .. }
            | Rvalue::Cast { .. }
            | Rvalue::AddressOf(_)
            | Rvalue::Load(_) => None,
        }
    }

    fn upper_bound(&self, local: LocalId) -> Option<i32> {
        let mut seen = HashSet::new();
        self.upper_bound_inner(local, &mut seen, 0)
    }

    fn upper_bound_inner(
        &self,
        local: LocalId,
        seen: &mut HashSet<LocalId>,
        depth: usize,
    ) -> Option<i32> {
        if depth > MAX_DEFINITION_DEPTH
            || !seen.insert(local)
            || local_address_is_taken(self.function, local)
            || local_defined_in_blocks(self.function, self.loop_blocks, local)
        {
            return None;
        }
        let (_, rvalue) = self.definition(local)?;
        match rvalue {
            Rvalue::Use(Operand::Const(ConstValue::I32(value))) => Some(*value),
            Rvalue::Use(source) => self.upper_bound_inner(operand_local(source)?, seen, depth + 1),
            Rvalue::Binary {
                op: MirBinaryOp::Rem,
                rhs: Operand::Const(ConstValue::I32(divisor)),
                ty: ScalarType::I32,
                ..
            } if *divisor > 0 => divisor.checked_sub(1),
            Rvalue::Unary { .. }
            | Rvalue::Binary { .. }
            | Rvalue::Cast { .. }
            | Rvalue::AddressOf(_)
            | Rvalue::Load(_) => None,
        }
    }
}

fn unique_dominating_outside_rvalue<'a>(
    function: &'a MirFunction,
    analyses: &AnalysisSnapshot,
    loop_blocks: &HashSet<BasicBlockId>,
    header: BasicBlockId,
    local: LocalId,
) -> Option<(BasicBlockId, &'a Rvalue)> {
    let mut definition = None;

    for (block_id, block) in function.blocks.iter() {
        if loop_blocks.contains(&block_id) {
            continue;
        }
        for statement in &block.statements {
            if !statement_defines_local(statement, local) {
                continue;
            }
            let Statement::Assign {
                place: Place::Local(actual),
                rvalue,
            } = statement
            else {
                return None;
            };
            if *actual != local || definition.is_some() {
                return None;
            }
            definition = Some((block_id, rvalue));
        }
        if matches!(
            &block.terminator,
            Terminator::Call {
                destination: Some(Place::Local(destination)),
                ..
            } if *destination == local
        ) {
            return None;
        }
    }

    let (block, rvalue) = definition?;
    analyses
        .dom()
        .dominates(block, header)
        .then_some((block, rvalue))
}

fn local_defined_in_blocks(
    function: &MirFunction,
    blocks: &HashSet<BasicBlockId>,
    local: LocalId,
) -> bool {
    blocks.iter().any(|block_id| {
        let Some(block) = function.blocks.get(*block_id) else {
            return true;
        };
        block
            .statements
            .iter()
            .any(|statement| statement_defines_local(statement, local))
            || matches!(
                &block.terminator,
                Terminator::Call {
                    destination: Some(Place::Local(destination)),
                    ..
                } if *destination == local
            )
    })
}

fn local_address_is_taken(function: &MirFunction, local: LocalId) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::AddressOf(place),
                    ..
                } if place_root_local(place) == Some(local)
            )
        })
    })
}

fn local_read_before_def_from(function: &MirFunction, start: BasicBlockId, local: LocalId) -> bool {
    let mut stack = vec![start];
    let mut seen = HashSet::new();

    while let Some(block_id) = stack.pop() {
        if !seen.insert(block_id) {
            continue;
        }
        let Some(block) = function.blocks.get(block_id) else {
            return true;
        };
        let mut killed = false;
        for statement in &block.statements {
            if statement_reads_local(statement, local) {
                return true;
            }
            if statement_defines_local(statement, local) {
                killed = true;
                break;
            }
        }
        if killed {
            continue;
        }
        if terminator_reads_local(&block.terminator, local) {
            return true;
        }
        if matches!(
            &block.terminator,
            Terminator::Call {
                destination: Some(Place::Local(destination)),
                ..
            } if *destination == local
        ) {
            // A direct call result is defined before control reaches the call
            // target, so later reads do not make the old loop value live-out.
            continue;
        }
        push_successors(&block.terminator, &mut stack);
    }

    false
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

fn push_successors(terminator: &Terminator, stack: &mut Vec<BasicBlockId>) {
    match terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => stack.push(*target),
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            stack.push(*false_target);
            stack.push(*true_target);
        }
        Terminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            stack.push(*default_target);
            stack.extend(cases.iter().map(|case| case.target));
        }
        Terminator::Return(_) | Terminator::Unreachable => {}
    }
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
        assign_binary(
            shape.add_temp,
            MirBinaryOp::Sub,
            copy_local(shape.limit),
            copy_local(shape.next_induction),
        ),
        assign_binary(
            shape.add_temp,
            MirBinaryOp::Mul,
            copy_local(shape.add_temp),
            const_i32(shape.increment),
        ),
        assign_binary(
            shape.add_temp,
            MirBinaryOp::Add,
            copy_local(shape.recurrence),
            copy_local(shape.add_temp),
        ),
        assign_binary(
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
        statements.push(Statement::Assign {
            place: Place::Local(shape.condition),
            rvalue: Rvalue::Use(const_i32(0)),
        });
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
    let _inserted = function.blocks.push(BasicBlock {
        statements,
        terminator: Terminator::Goto(shape.exit),
    });
    Ok(())
}

fn assign_binary(destination: LocalId, op: MirBinaryOp, lhs: Operand, rhs: Operand) -> Statement {
    Statement::Assign {
        place: Place::Local(destination),
        rvalue: Rvalue::Binary {
            op,
            lhs,
            rhs,
            ty: ScalarType::I32,
        },
    }
}

fn assign_copy(destination: LocalId, source: LocalId) -> Statement {
    Statement::Assign {
        place: Place::Local(destination),
        rvalue: Rvalue::Use(copy_local(source)),
    }
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn const_i32(value: i32) -> Operand {
    Operand::Const(ConstValue::I32(value))
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

fn operand_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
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
