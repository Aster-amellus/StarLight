use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::scev::ScevValue;
use crate::mir::core::expr::{
    SignedPow2QuotientTemps, assign_i32_binary, assign_i32_const, assign_local, const_i32,
    copied_local, copy_local, last_direct_i32_const_assignment, rvalue_use,
    signed_pow2_quotient_statements,
};
use crate::mir::core::loop_facts::{
    LoopEliminationContract, LoopExitFacts, LoopRewriteBoundaryError, LoopValueContract,
};
use crate::mir::core::loop_shape::{LoopConditionForm, LoopSimplifyForm};
use crate::mir::core::scalar_transfer::{ScalarBlockTransfer, ScalarValue, ScalarValueId};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, rejection_reasons};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, Operand, Rvalue,
    Statement, Terminator,
};

/// Summarizes exact scalar div/bit recurrences without changing iteration order.
///
/// This covers fixed-trip signed binary-digit folds and repeated signed
/// division by a positive power of two. Candidate discovery consumes block
/// transfer equations rather than statement templates, so copies, independent
/// instruction order, and dead total scalar expressions do not affect
/// recognition.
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
        Divisor => Capability, "rejected_divisor",
        Profitability => Profitability, "rejected_profitability",
        Scratch => Profitability, "rejected_scratch",
        LiveOut => Capability, "rejected_live_out",
        Overlap => Capability, "rejected_overlap",
    }
}

#[derive(Clone)]
enum Candidate {
    Digit(DigitCandidate),
    Quotient(PowerQuotientCandidate),
}

impl Candidate {
    fn mutated_blocks(&self) -> [BasicBlockId; 3] {
        match self {
            Self::Digit(candidate) => candidate.mutated_blocks(),
            Self::Quotient(candidate) => candidate.mutated_blocks(),
        }
    }

    fn fixed_iterations(&self) -> usize {
        match self {
            Self::Digit(candidate) => candidate.rounds as usize,
            Self::Quotient(_) => 0,
        }
    }
}

#[derive(Clone)]
struct DigitCandidate {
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

impl DigitCandidate {
    fn mutated_blocks(&self) -> [BasicBlockId; 3] {
        [self.preheader, self.header, self.body]
    }
}

#[derive(Clone)]
struct PowerQuotientCandidate {
    preheader: BasicBlockId,
    header: BasicBlockId,
    body: BasicBlockId,
    exit: BasicBlockId,
    induction: LocalId,
    bound: Operand,
    state: LocalId,
    divisor_shift: i32,
    zero_limit: i32,
    mask: LocalId,
    bias: LocalId,
}

impl PowerQuotientCandidate {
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
        let candidate_and_values =
            discover_digit_candidate(function, analyses, natural_loop, &form, &mut exit_facts)
                .map(|(candidate, values)| (Candidate::Digit(candidate), values));
        let candidate_and_values = if candidate_and_values.is_some() {
            candidate_and_values
        } else {
            match discover_power_quotient_candidate(
                function,
                analyses,
                natural_loop,
                &form,
                &mut exit_facts,
            ) {
                Ok(candidate) => {
                    candidate.map(|(candidate, values)| (Candidate::Quotient(candidate), values))
                }
                Err(reason) => {
                    counters.reject(reason);
                    continue;
                }
            }
        };
        let Some((candidate, values)) = candidate_and_values else {
            continue;
        };
        counters.inc("candidates_seen");
        match &candidate {
            Candidate::Digit(_) => counters.inc("digit_candidates_seen"),
            Candidate::Quotient(_) => counters.inc("quotient_candidates_seen"),
        }
        let boundary = match prove_candidate(function, analyses, &candidate, &values) {
            Ok(boundary) => boundary,
            Err(reason) => {
                counters.reject(reason);
                continue;
            }
        };
        if candidate
            .mutated_blocks()
            .into_iter()
            .any(|block| occupied_blocks.contains(&block))
        {
            counters.reject(Reject::Overlap);
            continue;
        }
        occupied_blocks.extend(candidate.mutated_blocks());
        candidates.push((candidate, boundary));
    }

    for (candidate, boundary) in &candidates {
        apply_candidate(function, candidate, *boundary)?;
    }
    if candidates.is_empty() {
        return Ok(ChangeSet::none());
    }
    counters.add("collapsed_loops", candidates.len());
    counters.add("eliminated_backedges", candidates.len());
    counters.add(
        "digit_loops_collapsed",
        candidates
            .iter()
            .filter(|(candidate, _)| matches!(candidate, Candidate::Digit(_)))
            .count(),
    );
    counters.add(
        "quotient_loops_collapsed",
        candidates
            .iter()
            .filter(|(candidate, _)| matches!(candidate, Candidate::Quotient(_)))
            .count(),
    );
    counters.add(
        "eliminated_fixed_iterations",
        candidates
            .iter()
            .map(|(candidate, _)| candidate.fixed_iterations())
            .sum(),
    );
    Ok(ChangeSet::cfg())
}

fn discover_digit_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    form: &LoopSimplifyForm,
    exit_facts: &mut Option<LoopExitFacts>,
) -> Option<(DigitCandidate, LoopValueContract)> {
    let control = analyses.counted_loop(function, natural_loop)?;
    if !control.has_single_latch_body(function, natural_loop, form)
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
    let body = control.latch;
    let transfer = ScalarBlockTransfer::analyze(function, function.blocks.get(body)?)?;
    let values = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg())
        .contract(function, form.region(), form.header())
        .ok()?;
    let digit = match_digit_fold(&transfer, &values, control.exit)?;
    let ScevValue::ConstI32(rounds) = control.start else {
        return None;
    };
    Some((
        DigitCandidate {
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

fn discover_power_quotient_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    form: &LoopSimplifyForm,
    exit_facts: &mut Option<LoopExitFacts>,
) -> Result<Option<(PowerQuotientCandidate, LoopValueContract)>, Reject> {
    let Some(control) = analyses.counted_loop(function, natural_loop) else {
        return Ok(None);
    };
    if !control.has_single_latch_body(function, natural_loop, form)
        || !control.has_exact_forward_lt_guard()
        || !control.has_zero_start_unit_step()
        || control.condition_form != LoopConditionForm::Direct
        || function
            .blocks
            .get(control.header)
            .is_none_or(|header| header.statements.len() != 1)
    {
        return Ok(None);
    }

    let Some(body_block) = function.blocks.get(control.latch) else {
        return Ok(None);
    };
    let mut saw_division = false;
    for statement in &body_block.statements {
        let Statement::Assign {
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Div,
                    rhs,
                    ty: crate::hir::ScalarType::I32,
                    ..
                },
            ..
        } = statement
        else {
            continue;
        };
        saw_division = true;
        let Some(divisor) = crate::mir::core::expr::operand_const_i32(rhs) else {
            return Err(Reject::Divisor);
        };
        if divisor <= 1 || !(divisor as u32).is_power_of_two() || divisor > (1 << 30) {
            return Err(Reject::Divisor);
        }
    }
    if !saw_division {
        return Ok(None);
    }

    let Some(transfer) = ScalarBlockTransfer::analyze(function, body_block) else {
        return Ok(None);
    };
    let values = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg())
        .contract(function, form.region(), form.header())
        .map_err(|_| Reject::LiveOut)?;
    let mut quotient_states = values
        .outputs()
        .iter()
        .filter(|output| output.exits().binary_search(&control.exit).is_ok())
        .filter_map(|output| {
            match_power_quotient(&transfer, output.local()).map(|divisor| (output.local(), divisor))
        });
    let Some((state, divisor)) = quotient_states.next() else {
        return Ok(None);
    };
    if quotient_states.next().is_some() {
        return Err(Reject::LiveOut);
    }

    let bound_local = match &control.bound {
        Operand::Const(crate::hir::ConstValue::I32(rounds)) => {
            if *rounds < 2 {
                return Err(Reject::Profitability);
            }
            None
        }
        operand => {
            let Some(local) = copied_local(operand) else {
                return Ok(None);
            };
            if values.inputs().binary_search(&local).is_err()
                || values.defined().binary_search(&local).is_ok()
            {
                return Ok(None);
            }
            if !is_nested_loop(natural_loop, analyses.loops()) {
                return Err(Reject::Profitability);
            }
            Some(local)
        }
    };

    let mut scratch = values
        .defined()
        .iter()
        .copied()
        .filter(|local| {
            *local != state
                && *local != control.induction
                && Some(*local) != bound_local
                && values.is_rewrite_private(*local)
        })
        .take(2);
    let Some(mask) = scratch.next() else {
        return Err(Reject::Scratch);
    };
    let Some(bias) = scratch.next() else {
        return Err(Reject::Scratch);
    };

    let divisor_shift = divisor.ilog2() as i32;
    Ok(Some((
        PowerQuotientCandidate {
            preheader: control.preheader,
            header: control.header,
            body: control.latch,
            exit: control.exit,
            induction: control.induction,
            bound: control.bound,
            state,
            divisor_shift,
            zero_limit: (I32_DIGITS + divisor_shift - 1) / divisor_shift,
            mask,
            bias,
        },
        values,
    )))
}

fn match_power_quotient(transfer: &ScalarBlockTransfer, state: LocalId) -> Option<i32> {
    let (value, divisor) = transfer.binary(transfer.output(state)?, MirBinaryOp::Div)?;
    (transfer.input(value) == Some(state)).then_some(transfer.constant(divisor)?)
}

fn is_nested_loop(natural_loop: &NaturalLoop, loops: &crate::mir::analysis::LoopInfo) -> bool {
    loops.loops.iter().any(|outer| {
        outer.header != natural_loop.header
            && outer.blocks.binary_search(&natural_loop.header).is_ok()
    })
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
) -> Result<LoopEliminationContract, Reject> {
    match candidate {
        Candidate::Digit(candidate) => prove_digit_candidate(function, analyses, candidate, values),
        Candidate::Quotient(candidate) => {
            prove_power_quotient_candidate(function, analyses, candidate, values)
        }
    }
}

fn prove_digit_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    candidate: &DigitCandidate,
    values: &LoopValueContract,
) -> Result<LoopEliminationContract, Reject> {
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
    values
        .elimination_contract(|local| local == candidate.accumulator)
        .map_err(|error| match error {
            LoopRewriteBoundaryError::AddressExposed(_) => Reject::AddressTaken,
            LoopRewriteBoundaryError::Output(_) => Reject::LiveOut,
        })
}

fn prove_power_quotient_candidate(
    _function: &MirFunction,
    analyses: &AnalysisSnapshot,
    candidate: &PowerQuotientCandidate,
    values: &LoopValueContract,
) -> Result<LoopEliminationContract, Reject> {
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
        || !values.is_output_at(candidate.state, candidate.exit)
    {
        return Err(Reject::MissingPreheader);
    }
    values
        .elimination_contract(|local| local == candidate.state || local == candidate.induction)
        .map_err(|error| match error {
            LoopRewriteBoundaryError::AddressExposed(_) => Reject::AddressTaken,
            LoopRewriteBoundaryError::Output(_) => Reject::LiveOut,
        })
}

fn apply_candidate(
    function: &mut MirFunction,
    candidate: &Candidate,
    boundary: LoopEliminationContract,
) -> Result<(), CompileError> {
    match candidate {
        Candidate::Digit(candidate) => apply_digit_candidate(function, candidate, boundary),
        Candidate::Quotient(candidate) => {
            apply_power_quotient_candidate(function, candidate, boundary)
        }
    }
}

fn apply_digit_candidate(
    function: &mut MirFunction,
    candidate: &DigitCandidate,
    _boundary: LoopEliminationContract,
) -> Result<(), CompileError> {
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

fn apply_power_quotient_candidate(
    function: &mut MirFunction,
    candidate: &PowerQuotientCandidate,
    _boundary: LoopEliminationContract,
) -> Result<(), CompileError> {
    if !matches!(
        function.blocks.get(candidate.header).map(|block| &block.terminator),
        Some(Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        }) if *false_target == candidate.exit && *true_target == candidate.body
    ) || !matches!(
        function.blocks.get(candidate.body).map(|block| &block.terminator),
        Some(Terminator::Goto(target)) if *target == candidate.header
    ) {
        return Err(CompileError::new(
            "power quotient loop changed before rewrite",
        ));
    }

    let mut fast_statements = Vec::with_capacity(8);
    fast_statements.push(assign_i32_binary(
        candidate.induction,
        MirBinaryOp::Mul,
        candidate.bound.clone(),
        const_i32(candidate.divisor_shift),
    ));
    let quotient = signed_pow2_quotient_statements(
        candidate.state,
        candidate.state,
        candidate.induction,
        SignedPow2QuotientTemps {
            mask: candidate.mask,
            bias: candidate.bias,
        },
    )
    .ok_or_else(|| CompileError::new("overlapping power quotient scratch locals"))?;
    fast_statements.extend(quotient);
    fast_statements.push(assign_local(
        candidate.induction,
        rvalue_use(candidate.bound.clone()),
    ));

    let zero_statements = vec![
        assign_i32_const(candidate.state, 0),
        assign_local(candidate.induction, rvalue_use(candidate.bound.clone())),
    ];

    let fast = function.blocks.push(BasicBlock {
        statements: fast_statements,
        terminator: Terminator::Goto(candidate.exit),
    });
    let zero = function.blocks.push(BasicBlock {
        statements: zero_statements,
        terminator: Terminator::Goto(candidate.exit),
    });

    // PERF: The original loop performs one serial signed division and one
    // backedge per round. Positive counts below the i32 zero limit use one
    // exact variable-shift quotient; larger counts are known to produce zero.
    // The untouched header remains the zero-trip path for nonpositive counts.
    let body = function
        .blocks
        .get_mut(candidate.body)
        .ok_or_else(|| CompileError::new("missing power quotient loop body"))?;
    body.statements = vec![assign_i32_binary(
        candidate.mask,
        MirBinaryOp::Ge,
        candidate.bound.clone(),
        const_i32(candidate.zero_limit),
    )];
    body.terminator = Terminator::SwitchBool {
        discr: copy_local(candidate.mask),
        false_target: fast,
        true_target: zero,
    };
    Ok(())
}

fn local_binary(destination: LocalId, op: MirBinaryOp, lhs: LocalId, rhs: Operand) -> Statement {
    assign_i32_binary(destination, op, copy_local(lhs), rhs)
}

fn has_structural_candidate(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        if !matches!(block.terminator, Terminator::Goto(_)) {
            return false;
        }
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::Div,
                        ty: crate::hir::ScalarType::I32,
                        ..
                    },
                    ..
                }
            )
        }) || ScalarBlockTransfer::analyze(function, block).is_some_and(|transfer| {
            transfer
                .defined_locals()
                .any(|local| match_accumulator(&transfer, local).is_some())
        })
    })
}
