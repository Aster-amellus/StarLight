use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::scev::ScevValue;
use crate::mir::core::expr::{
    assign_i32_binary, const_i32, copy_local, last_direct_i32_const_assignment,
};
use crate::mir::core::loop_facts::{LoopExitFacts, LoopValueContract};
use crate::mir::core::loop_shape::{LoopConditionForm, LoopSimplifyForm};
use crate::mir::core::scalar_transfer::{ScalarBlockTransfer, ScalarValue, ScalarValueId};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, rejection_reasons};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, Operand, Statement, Terminator,
};

/// Summarizes a fixed-trip signed binary-digit fold as one i32 expression.
///
/// Candidate discovery consumes the block's scalar transfer equations, not a
/// statement template. Copies, independent instruction order, and dead total
/// scalar expressions therefore do not affect recognition.
pub struct LoopBitwiseDigitReduction;

const I32_DIGITS: i32 = 32;

impl MirPass for LoopBitwiseDigitReduction {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-bitwise-digit-reduction",
            "STARLIGHT_DISABLE_LOOP_BITWISE_DIGIT_REDUCTION",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut counters = PassCounters::default();
        let mut total_change = ChangeSet::none();
        for function in &mut program.functions {
            // PERF: Avoid CFG, dominator, loop, and SCEV construction for
            // functions without the two quotient/remainder recurrences.
            if !has_structural_candidate(function) {
                continue;
            }
            counters.inc("functions_analyzed");
            let analyses = ctx.snapshot_function(function, AnalysisUsage::scev_loops());
            total_change =
                total_change.union(optimize_function(function, &analyses, &mut counters)?);
        }
        counters.record(self.info().name, ctx);
        Ok(total_change.preserved())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DigitOp {
    And,
    Or,
    Xor,
}

impl DigitOp {
    const fn mir_op(self) -> MirBinaryOp {
        match self {
            Self::And => MirBinaryOp::BitAnd,
            Self::Or => MirBinaryOp::BitOr,
            Self::Xor => MirBinaryOp::BitXor,
        }
    }
}

rejection_reasons! {
    #[derive(Debug, Clone, Copy)]
    enum Reject {
        MissingPreheader => Capability, "rejected_preheader",
        AddressTaken => Capability, "rejected_address_taken",
        InitialState => Capability, "rejected_initial_state",
        TripCount => Capability, "rejected_trip_count",
        LiveOut => Capability, "rejected_live_out",
        Overlap => Capability, "rejected_overlap",
    }
}

#[derive(Clone)]
struct Candidate {
    op: DigitOp,
    preheader: BasicBlockId,
    header: BasicBlockId,
    body: BasicBlockId,
    exit: BasicBlockId,
    lhs: LocalId,
    rhs: LocalId,
    accumulator: LocalId,
    power: LocalId,
    rounds: i32,
}

impl Candidate {
    fn mutated_blocks(&self) -> [BasicBlockId; 3] {
        [self.preheader, self.header, self.body]
    }
}

#[derive(Debug, Clone, Copy)]
struct DigitFold {
    op: DigitOp,
    lhs: LocalId,
    rhs: LocalId,
    accumulator: LocalId,
    power: LocalId,
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut occupied_blocks = HashSet::new();
    let mut candidates = Vec::new();
    let mut exit_facts = None;

    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        let Some(form) = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop) else {
            continue;
        };
        let Some((candidate, values)) =
            discover_candidate(function, analyses, natural_loop, &form, &mut exit_facts)
        else {
            continue;
        };
        counters.inc("candidates_seen");
        if let Err(reason) = prove_candidate(function, analyses, &candidate, &values) {
            counters.reject(reason);
            continue;
        }
        if candidate
            .mutated_blocks()
            .into_iter()
            .any(|block| occupied_blocks.contains(&block))
        {
            counters.reject(Reject::Overlap);
            continue;
        }
        occupied_blocks.extend(candidate.mutated_blocks());
        candidates.push(candidate);
    }

    for candidate in &candidates {
        apply_candidate(function, candidate)?;
    }
    if candidates.is_empty() {
        return Ok(ChangeSet::none());
    }
    counters.add("collapsed_loops", candidates.len());
    counters.add("eliminated_backedges", candidates.len());
    counters.add(
        "eliminated_fixed_iterations",
        candidates
            .iter()
            .map(|candidate| candidate.rounds as usize)
            .sum(),
    );
    Ok(ChangeSet::cfg())
}

fn discover_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    form: &LoopSimplifyForm,
    exit_facts: &mut Option<LoopExitFacts>,
) -> Option<(Candidate, LoopValueContract)> {
    let body = form.latch();
    if natural_loop.blocks.len() != 2
        || natural_loop.header == body
        || form.unique_plain_goto_latch(function) != Some(body)
    {
        return None;
    }
    let control = analyses.counted_loop(function, natural_loop)?;
    if control.preheader != form.preheader()
        || control.header != form.header()
        || control.body != body
        || control.latch != body
        || form.dedicated_exits() != [control.exit]
        || control.original_predicate != MirBinaryOp::Ne
        || control.predicate != MirBinaryOp::Ne
        || !control.induction_on_lhs
        || !control.body_on_true
        || control.condition_form != LoopConditionForm::Direct
        || control.comparison_statement != 0
        || !control.guard_suffix_is_exact
        || control.step != -1
        || !matches!(
            control.bound,
            Operand::Const(crate::hir::ConstValue::I32(0))
        )
        || function
            .blocks
            .get(control.header)
            .is_none_or(|header| header.statements.len() != 1)
    {
        return None;
    }
    let transfer = ScalarBlockTransfer::analyze(function, function.blocks.get(body)?)?;
    let values = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg())
        .contract(function, form.region(), form.header())
        .ok()?;
    let digit = match_digit_fold(&transfer, &values, control.exit)?;
    let ScevValue::ConstI32(rounds) = control.start else {
        return None;
    };
    Some((
        Candidate {
            op: digit.op,
            preheader: control.preheader,
            header: control.header,
            body,
            exit: control.exit,
            lhs: digit.lhs,
            rhs: digit.rhs,
            accumulator: digit.accumulator,
            power: digit.power,
            rounds,
        },
        values,
    ))
}

fn match_digit_fold(
    transfer: &ScalarBlockTransfer,
    values: &LoopValueContract,
    exit: BasicBlockId,
) -> Option<DigitFold> {
    let mut matches = values
        .outputs()
        .iter()
        .filter(|output| output.exits().binary_search(&exit).is_ok())
        .filter_map(|output| match_accumulator(transfer, output.local()));
    let fold = matches.next()?;
    matches.next().is_none().then_some(fold)
}

fn match_accumulator(transfer: &ScalarBlockTransfer, accumulator: LocalId) -> Option<DigitFold> {
    let (first, second) = transfer.binary(transfer.output(accumulator)?, MirBinaryOp::Add)?;
    let selected = match (transfer.input(first), transfer.input(second)) {
        (Some(local), None) if local == accumulator => second,
        (None, Some(local)) if local == accumulator => first,
        _ => return None,
    };
    let (first, second) = transfer.binary(selected, MirBinaryOp::BitAnd)?;
    [(first, second), (second, first)]
        .into_iter()
        .find_map(|(power_value, mask)| {
            let power = transfer.input(power_value)?;
            let combined = transfer.unary(mask, crate::mir::MirUnaryOp::Neg)?;
            let (op, lhs, rhs) = match transfer.value(combined) {
                ScalarValue::Binary {
                    op: MirBinaryOp::BitAnd,
                    lhs,
                    rhs,
                } => (DigitOp::And, lhs, rhs),
                ScalarValue::Binary {
                    op: MirBinaryOp::BitOr,
                    lhs,
                    rhs,
                } => (DigitOp::Or, lhs, rhs),
                ScalarValue::Binary {
                    op: MirBinaryOp::Ne,
                    lhs,
                    rhs,
                } => (DigitOp::Xor, lhs, rhs),
                _ => return None,
            };
            let (lhs, rhs) = match op {
                DigitOp::And | DigitOp::Or => (
                    match_digit_predicate(transfer, lhs)?,
                    match_digit_predicate(transfer, rhs)?,
                ),
                DigitOp::Xor => (
                    match_digit_remainder(transfer, lhs)?,
                    match_digit_remainder(transfer, rhs)?,
                ),
            };
            if lhs == rhs
                || [lhs, rhs, accumulator].contains(&power)
                || !is_shift_recurrence(transfer, power)
                || !is_quotient_recurrence(transfer, lhs)
                || !is_quotient_recurrence(transfer, rhs)
            {
                return None;
            }
            Some(DigitFold {
                op,
                lhs,
                rhs,
                accumulator,
                power,
            })
        })
}

fn match_digit_remainder(
    transfer: &ScalarBlockTransfer,
    remainder: ScalarValueId,
) -> Option<LocalId> {
    let (input, radix) = transfer.binary(remainder, MirBinaryOp::Rem)?;
    (transfer.constant(radix) == Some(2)).then(|| transfer.input(input))?
}

fn match_digit_predicate(
    transfer: &ScalarBlockTransfer,
    predicate: ScalarValueId,
) -> Option<LocalId> {
    let (first, second) = transfer.binary(predicate, MirBinaryOp::Eq)?;
    let remainder = match (transfer.constant(first), transfer.constant(second)) {
        (Some(1), None) => second,
        (None, Some(1)) => first,
        _ => return None,
    };
    let (input_value, radix) = transfer.binary(remainder, MirBinaryOp::Rem)?;
    (transfer.constant(radix) == Some(2)).then(|| transfer.input(input_value))?
}

fn is_quotient_recurrence(transfer: &ScalarBlockTransfer, local: LocalId) -> bool {
    transfer
        .output(local)
        .and_then(|value| transfer.binary(value, MirBinaryOp::Div))
        .is_some_and(|(value, divisor)| {
            transfer.input(value) == Some(local) && transfer.constant(divisor) == Some(2)
        })
}

fn is_shift_recurrence(transfer: &ScalarBlockTransfer, local: LocalId) -> bool {
    transfer
        .output(local)
        .and_then(|value| transfer.binary(value, MirBinaryOp::Shl))
        .is_some_and(|(value, amount)| {
            transfer.input(value) == Some(local) && transfer.constant(amount) == Some(1)
        })
}

fn prove_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    candidate: &Candidate,
    values: &LoopValueContract,
) -> Result<(), Reject> {
    if candidate
        .mutated_blocks()
        .into_iter()
        .chain([candidate.exit])
        .collect::<HashSet<_>>()
        .len()
        != 4
        || !analyses
            .dom()
            .dominates(candidate.preheader, candidate.header)
    {
        return Err(Reject::MissingPreheader);
    }
    if values.has_address_exposed_defs() {
        return Err(Reject::AddressTaken);
    }
    if candidate.rounds <= 0 {
        return Err(Reject::TripCount);
    }
    let Some(preheader) = function.blocks.get(candidate.preheader) else {
        return Err(Reject::MissingPreheader);
    };
    if last_direct_i32_const_assignment(preheader, candidate.accumulator) != Some(0)
        || last_direct_i32_const_assignment(preheader, candidate.power) != Some(1)
    {
        return Err(Reject::InitialState);
    }
    if values
        .defined()
        .iter()
        .copied()
        .filter(|local| *local != candidate.accumulator)
        .any(|local| values.is_observable_at(local, candidate.exit))
    {
        return Err(Reject::LiveOut);
    }
    Ok(())
}

fn apply_candidate(function: &mut MirFunction, candidate: &Candidate) -> Result<(), CompileError> {
    let lhs = candidate.lhs;
    let rhs = candidate.rhs;
    let accumulator = candidate.accumulator;
    let power = candidate.power;
    let mut statements = Vec::with_capacity(12);
    if candidate.op == DigitOp::Xor {
        // PERF: Replace `rounds` executions of two signed div/rem recurrences
        // and a conditional update with eleven total i32 ALU operations.
        statements.extend([
            local_binary(power, MirBinaryOp::Shr, lhs, const_i32(31)),
            local_binary(lhs, MirBinaryOp::BitXor, lhs, copy_local(power)),
            local_binary(lhs, MirBinaryOp::Sub, lhs, copy_local(power)),
            local_binary(accumulator, MirBinaryOp::Shr, rhs, const_i32(31)),
            local_binary(rhs, MirBinaryOp::BitXor, rhs, copy_local(accumulator)),
            local_binary(rhs, MirBinaryOp::Sub, rhs, copy_local(accumulator)),
            local_binary(power, MirBinaryOp::BitXor, power, copy_local(accumulator)),
            local_binary(accumulator, MirBinaryOp::BitXor, lhs, copy_local(rhs)),
            local_binary(lhs, MirBinaryOp::BitAnd, lhs, copy_local(rhs)),
            local_binary(lhs, MirBinaryOp::BitAnd, lhs, copy_local(power)),
            local_binary(
                accumulator,
                MirBinaryOp::BitOr,
                accumulator,
                copy_local(lhs),
            ),
        ]);
    } else {
        for input in [lhs, rhs] {
            statements.extend([
                local_binary(power, MirBinaryOp::Shr, input, const_i32(31)),
                local_binary(power, MirBinaryOp::BitXor, power, const_i32(-1)),
                local_binary(input, MirBinaryOp::BitAnd, input, copy_local(power)),
            ]);
        }
        statements.push(local_binary(
            accumulator,
            candidate.op.mir_op(),
            lhs,
            copy_local(rhs),
        ));
    }
    if candidate.rounds < I32_DIGITS {
        statements.push(local_binary(
            accumulator,
            MirBinaryOp::BitAnd,
            accumulator,
            const_i32(((1u32 << candidate.rounds as u32) - 1) as i32),
        ));
    }

    if !matches!(
        function.blocks.get(candidate.preheader).map(|block| &block.terminator),
        Some(Terminator::Goto(target)) if *target == candidate.header
    ) {
        return Err(CompileError::new(
            "bitwise reduction preheader changed before rewrite",
        ));
    }
    // PERF: One summary replaces every digit iteration and backedge. The
    // loop-closed contract proves both input locals and `power` dead on exit,
    // so using them as result/scratch storage adds no local or live range.
    let preheader = function
        .blocks
        .get_mut(candidate.preheader)
        .ok_or_else(|| CompileError::new("missing bitwise reduction preheader"))?;
    preheader.statements.extend(statements);
    preheader.terminator = Terminator::Goto(candidate.exit);
    for block_id in [candidate.header, candidate.body] {
        let block = function
            .blocks
            .get_mut(block_id)
            .ok_or_else(|| CompileError::new("missing bitwise reduction loop block"))?;
        block.statements.clear();
        block.terminator = Terminator::Unreachable;
    }
    Ok(())
}

fn local_binary(destination: LocalId, op: MirBinaryOp, lhs: LocalId, rhs: Operand) -> Statement {
    assign_i32_binary(destination, op, copy_local(lhs), rhs)
}

fn has_structural_candidate(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        matches!(block.terminator, Terminator::Goto(_))
            && ScalarBlockTransfer::analyze(function, block).is_some_and(|transfer| {
                transfer
                    .defined_locals()
                    .any(|local| match_accumulator(&transfer, local).is_some())
            })
    })
}
