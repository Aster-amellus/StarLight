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
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, Operand, Rvalue,
    Statement, Terminator,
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
}

impl DigitOp {
    const fn mir_op(self) -> MirBinaryOp {
        match self {
            Self::And => MirBinaryOp::BitAnd,
            Self::Or => MirBinaryOp::BitOr,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Reject {
    MissingPreheader,
    AddressTaken,
    InitialState,
    TripCount,
    LiveOut,
    SideEntry,
    Overlap,
}

impl RejectReason for Reject {
    fn class(self) -> RejectClass {
        RejectClass::Capability
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::MissingPreheader => "rejected_preheader",
            Self::AddressTaken => "rejected_address_taken",
            Self::InitialState => "rejected_initial_state",
            Self::TripCount => "rejected_trip_count",
            Self::LiveOut => "rejected_live_out",
            Self::SideEntry => "rejected_side_entry",
            Self::Overlap => "rejected_overlap",
        }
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
        if has_body_side_entry(function, analyses, natural_loop) {
            counters.reject(Reject::SideEntry);
            continue;
        }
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
    let (first, second) = binary(transfer, transfer.output(accumulator)?, MirBinaryOp::Add)?;
    let selected = match (input(transfer, first), input(transfer, second)) {
        (Some(local), None) if local == accumulator => second,
        (None, Some(local)) if local == accumulator => first,
        _ => return None,
    };
    let (first, second) = binary(transfer, selected, MirBinaryOp::BitAnd)?;
    [(first, second), (second, first)]
        .into_iter()
        .find_map(|(power_value, mask)| {
            let power = input(transfer, power_value)?;
            let combined = unary(transfer, mask, crate::mir::MirUnaryOp::Neg)?;
            let (op, lhs_predicate, rhs_predicate) = match transfer.value(combined) {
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
                _ => return None,
            };
            let lhs = match_digit_predicate(transfer, lhs_predicate)?;
            let rhs = match_digit_predicate(transfer, rhs_predicate)?;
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

fn match_digit_predicate(
    transfer: &ScalarBlockTransfer,
    predicate: ScalarValueId,
) -> Option<LocalId> {
    let (first, second) = binary(transfer, predicate, MirBinaryOp::Eq)?;
    let remainder = match (constant(transfer, first), constant(transfer, second)) {
        (Some(1), None) => second,
        (None, Some(1)) => first,
        _ => return None,
    };
    let (input_value, radix) = binary(transfer, remainder, MirBinaryOp::Rem)?;
    (constant(transfer, radix) == Some(2)).then(|| input(transfer, input_value))?
}

fn is_quotient_recurrence(transfer: &ScalarBlockTransfer, local: LocalId) -> bool {
    transfer
        .output(local)
        .and_then(|value| binary(transfer, value, MirBinaryOp::Div))
        .is_some_and(|(value, divisor)| {
            input(transfer, value) == Some(local) && constant(transfer, divisor) == Some(2)
        })
}

fn is_shift_recurrence(transfer: &ScalarBlockTransfer, local: LocalId) -> bool {
    transfer
        .output(local)
        .and_then(|value| binary(transfer, value, MirBinaryOp::Shl))
        .is_some_and(|(value, amount)| {
            input(transfer, value) == Some(local) && constant(transfer, amount) == Some(1)
        })
}

fn binary(
    transfer: &ScalarBlockTransfer,
    value: ScalarValueId,
    expected: MirBinaryOp,
) -> Option<(ScalarValueId, ScalarValueId)> {
    match transfer.value(value) {
        ScalarValue::Binary { op, lhs, rhs } if op == expected => Some((lhs, rhs)),
        _ => None,
    }
}

fn unary(
    transfer: &ScalarBlockTransfer,
    value: ScalarValueId,
    expected: crate::mir::MirUnaryOp,
) -> Option<ScalarValueId> {
    match transfer.value(value) {
        ScalarValue::Unary { op, arg } if op == expected => Some(arg),
        _ => None,
    }
}

fn input(transfer: &ScalarBlockTransfer, value: ScalarValueId) -> Option<LocalId> {
    match transfer.value(value) {
        ScalarValue::Input(local) => Some(local),
        _ => None,
    }
}

fn constant(transfer: &ScalarBlockTransfer, value: ScalarValueId) -> Option<i32> {
    match transfer.value(value) {
        ScalarValue::Const(constant) => Some(constant),
        _ => None,
    }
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
    let mut statements = Vec::with_capacity(8);
    for input in [candidate.lhs, candidate.rhs] {
        statements.extend([
            assign_i32_binary(
                candidate.power,
                MirBinaryOp::Shr,
                copy_local(input),
                const_i32(31),
            ),
            assign_i32_binary(
                candidate.power,
                MirBinaryOp::BitXor,
                copy_local(candidate.power),
                const_i32(-1),
            ),
            assign_i32_binary(
                input,
                MirBinaryOp::BitAnd,
                copy_local(input),
                copy_local(candidate.power),
            ),
        ]);
    }
    statements.push(assign_i32_binary(
        candidate.accumulator,
        candidate.op.mir_op(),
        copy_local(candidate.lhs),
        copy_local(candidate.rhs),
    ));
    if candidate.rounds < I32_DIGITS {
        statements.push(assign_i32_binary(
            candidate.accumulator,
            MirBinaryOp::BitAnd,
            copy_local(candidate.accumulator),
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

fn has_body_side_entry(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
) -> bool {
    let Some(body_id) = natural_loop.unique_latch() else {
        return false;
    };
    let Some(body) = function.blocks.get(body_id) else {
        return false;
    };
    natural_loop.header != body_id
        && is_digit_body_prefilter(body)
        && matches!(body.terminator, Terminator::Goto(target) if target == natural_loop.header)
        && analyses.cfg().predecessors(body_id) != [natural_loop.header]
}

fn has_structural_candidate(function: &MirFunction) -> bool {
    function
        .blocks
        .iter()
        .any(|(_, block)| is_digit_body_prefilter(block))
}

fn is_digit_body_prefilter(block: &BasicBlock) -> bool {
    matches!(block.terminator, Terminator::Goto(_))
        && [MirBinaryOp::Rem, MirBinaryOp::Div]
            .into_iter()
            .all(|expected| {
                block
                    .statements
                    .iter()
                    .filter(|statement| {
                        matches!(
                            statement,
                            Statement::Assign {
                                rvalue: Rvalue::Binary {
                                    op,
                                    ty: crate::hir::ScalarType::I32,
                                    ..
                                },
                                ..
                            } if *op == expected
                        )
                    })
                    .count()
                    >= 2
            })
}
