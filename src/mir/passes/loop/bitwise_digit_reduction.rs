use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::scev::ScevValue;
use crate::mir::core::expr::{
    assign_i32_binary, assigned_copy, assigned_i32_binary, assigned_i32_binary_locals,
    assigned_i32_binary_rhs_const, assigned_i32_unary_local, const_i32,
    copied_local as operand_local, copy_local, last_direct_i32_const_assignment,
};
use crate::mir::core::loop_facts::LoopExitFacts;
use crate::mir::core::loop_shape::{LoopConditionForm, unique_goto_preheader};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType, Statement, Terminator,
};

/// Replaces a fixed-trip signed binary-digit AND/OR reduction with its scalar
/// closed form.
///
/// Signed SysY remainder is the important semantic boundary: a negative value
/// produces remainders 0 or -1 while repeatedly dividing by two, so
/// `remainder == 1` contributes no bits. The original loop therefore computes
/// the requested bitwise operation after mapping each negative input to zero;
/// it is not equivalent to an unconditional bitwise operation on the inputs.
pub struct LoopBitwiseDigitReduction;

const I32_DIGITS: i32 = 32;
const BODY_STATEMENT_COUNT: usize = 18;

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
            // PERF: Loop discovery is more expensive than the exact body-size
            // and opcode prefilter. Most functions therefore pay one linear
            // MIR scan and do not request dominator or loop analyses.
            if !has_structural_candidate(function) {
                continue;
            }
            counters.inc("functions_analyzed");
            let analyses = ctx.snapshot_function(function, AnalysisUsage::scev_loops());
            let change = optimize_function(function, &analyses, &mut counters)?;
            total_change = total_change.union(change);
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
    MultipleLatches,
    MissingPreheader,
    UnsupportedLocals,
    AddressTaken,
    InitialState,
    TripCount,
    LiveOut,
    SideEntry,
    Overlap,
}

impl RejectReason for Reject {
    fn class(self) -> RejectClass {
        match self {
            Self::MultipleLatches
            | Self::MissingPreheader
            | Self::UnsupportedLocals
            | Self::AddressTaken
            | Self::InitialState
            | Self::TripCount
            | Self::LiveOut
            | Self::SideEntry
            | Self::Overlap => RejectClass::Capability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::MultipleLatches => "rejected_multiple_latches",
            Self::MissingPreheader => "rejected_preheader",
            Self::UnsupportedLocals => "rejected_locals",
            Self::AddressTaken => "rejected_address_taken",
            Self::InitialState => "rejected_initial_state",
            Self::TripCount => "rejected_trip_count",
            Self::LiveOut => "rejected_live_out",
            Self::SideEntry => "rejected_side_entry",
            Self::Overlap => "rejected_overlap",
        }
    }
}

#[derive(Clone, Copy)]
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
    // The loop makes these six values dead on exit. Reusing them for the
    // summary avoids adding six independent locals for the mask chain.
    scratch: [LocalId; 6],
    defined_locals: [LocalId; 19],
}

impl Candidate {
    fn mutated_blocks(self) -> [BasicBlockId; 3] {
        [self.preheader, self.header, self.body]
    }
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

        let Some(candidate) = discover_candidate(function, analyses, natural_loop) else {
            continue;
        };
        counters.inc("candidates_seen");

        if natural_loop.unique_latch().is_none() {
            counters.reject(Reject::MultipleLatches);
            continue;
        }

        if let Err(reason) = prove_candidate(function, analyses, candidate, &mut exit_facts) {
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

    if candidates.is_empty() {
        return Ok(ChangeSet::none());
    }

    for candidate in candidates.iter().copied() {
        apply_candidate(function, candidate)?;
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

fn has_body_side_entry(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
) -> bool {
    let Some(latch) = natural_loop.unique_latch() else {
        return false;
    };
    if natural_loop.header == latch {
        return false;
    }
    let Some(body) = function.blocks.get(latch) else {
        return false;
    };
    // Restrict the diagnostic to the same exact digit-body prefilter so an
    // arbitrary irreducible loop does not inflate this pass's reject stats.
    body.statements.len() == BODY_STATEMENT_COUNT
        && matches!(body.terminator, Terminator::Goto(target) if target == natural_loop.header)
        && body
            .statements
            .iter()
            .filter(|statement| is_binary_statement(statement, MirBinaryOp::Rem))
            .count()
            == 2
        && body
            .statements
            .iter()
            .filter(|statement| is_binary_statement(statement, MirBinaryOp::Div))
            .count()
            == 2
        && analyses.cfg().predecessors(latch) != [natural_loop.header]
}

fn has_structural_candidate(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.statements.len() == BODY_STATEMENT_COUNT
            && matches!(block.terminator, Terminator::Goto(_))
            && block
                .statements
                .iter()
                .filter(|statement| is_binary_statement(statement, MirBinaryOp::Rem))
                .count()
                == 2
            && block
                .statements
                .iter()
                .filter(|statement| is_binary_statement(statement, MirBinaryOp::Div))
                .count()
                == 2
    })
}

fn discover_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
) -> Option<Candidate> {
    let latch = natural_loop.unique_latch()?;
    if natural_loop.blocks.len() != 2 || natural_loop.header == latch {
        return None;
    }
    let header = function.blocks.get(natural_loop.header)?;
    let body_id = latch;
    let body = function.blocks.get(body_id)?;
    if !natural_loop.blocks.contains(&natural_loop.header)
        || !natural_loop.blocks.contains(&body_id)
    {
        return None;
    }
    let preheader = unique_goto_preheader(function, analyses.cfg(), natural_loop)?;
    let control = analyses.counted_loop(function, natural_loop)?;
    if control.preheader != preheader
        || control.header != natural_loop.header
        || control.body != body_id
        || control.latch != body_id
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
            crate::mir::Operand::Const(crate::hir::ConstValue::I32(0))
        )
        || header.statements.len() != 1
    {
        return None;
    }
    let condition = control.comparison;
    let counter = control.induction;
    let ScevValue::ConstI32(rounds) = control.start else {
        return None;
    };

    let [
        lhs_remainder_statement,
        lhs_bit_statement,
        rhs_remainder_statement,
        rhs_bit_statement,
        lhs_quotient_statement,
        lhs_update_statement,
        rhs_quotient_statement,
        rhs_update_statement,
        lhs_predicate_statement,
        rhs_predicate_statement,
        combine_statement,
        mask_statement,
        selected_statement,
        accumulate_statement,
        next_power_statement,
        power_update_statement,
        next_counter_statement,
        counter_update_statement,
    ] = body.statements.as_slice()
    else {
        return None;
    };

    let (lhs_remainder, lhs) =
        assign_binary_local_const(lhs_remainder_statement, MirBinaryOp::Rem, 2)?;
    let (lhs_bit, copied_lhs_remainder) = assigned_copy(lhs_bit_statement)?;
    if copied_lhs_remainder != lhs_remainder {
        return None;
    }
    let (rhs_remainder, rhs) =
        assign_binary_local_const(rhs_remainder_statement, MirBinaryOp::Rem, 2)?;
    let (rhs_bit, copied_rhs_remainder) = assigned_copy(rhs_bit_statement)?;
    if copied_rhs_remainder != rhs_remainder {
        return None;
    }

    let (lhs_quotient, divided_lhs) =
        assign_binary_local_const(lhs_quotient_statement, MirBinaryOp::Div, 2)?;
    let (updated_lhs, copied_lhs_quotient) = assigned_copy(lhs_update_statement)?;
    if divided_lhs != lhs || updated_lhs != lhs || copied_lhs_quotient != lhs_quotient {
        return None;
    }
    let (rhs_quotient, divided_rhs) =
        assign_binary_local_const(rhs_quotient_statement, MirBinaryOp::Div, 2)?;
    let (updated_rhs, copied_rhs_quotient) = assigned_copy(rhs_update_statement)?;
    if divided_rhs != rhs || updated_rhs != rhs || copied_rhs_quotient != rhs_quotient {
        return None;
    }

    let (lhs_predicate, compared_lhs_remainder) =
        assign_binary_local_const(lhs_predicate_statement, MirBinaryOp::Eq, 1)?;
    let (rhs_predicate, compared_rhs_remainder) =
        assign_binary_local_const(rhs_predicate_statement, MirBinaryOp::Eq, 1)?;
    if compared_lhs_remainder != lhs_remainder || compared_rhs_remainder != rhs_remainder {
        return None;
    }

    let (combined, combine_op, first_predicate, second_predicate) =
        assigned_i32_binary_locals(combine_statement)?;
    if !same_unordered_pair(
        first_predicate,
        second_predicate,
        lhs_predicate,
        rhs_predicate,
    ) {
        return None;
    }
    let op = match combine_op {
        MirBinaryOp::BitAnd => DigitOp::And,
        MirBinaryOp::BitOr => DigitOp::Or,
        _ => return None,
    };

    let (mask, negated) = assigned_i32_unary_local(mask_statement, crate::mir::MirUnaryOp::Neg)?;
    if negated != combined {
        return None;
    }
    let (selected, selected_op, selected_lhs, selected_rhs) =
        assigned_i32_binary_locals(selected_statement)?;
    if selected_op != MirBinaryOp::BitAnd {
        return None;
    }
    let power = if selected_lhs == mask && selected_rhs != mask {
        selected_rhs
    } else if selected_rhs == mask && selected_lhs != mask {
        selected_lhs
    } else {
        return None;
    };

    let (accumulator, accumulate_op, accumulate_lhs, accumulate_rhs) =
        assigned_i32_binary_locals(accumulate_statement)?;
    if accumulate_op != MirBinaryOp::Add
        || !same_unordered_pair(accumulate_lhs, accumulate_rhs, accumulator, selected)
    {
        return None;
    }

    let (next_power, shifted_power) =
        assign_binary_local_const(next_power_statement, MirBinaryOp::Shl, 1)?;
    let (updated_power, copied_next_power) = assigned_copy(power_update_statement)?;
    if shifted_power != power || updated_power != power || copied_next_power != next_power {
        return None;
    }
    let (next_counter, decremented_counter) =
        assign_binary_local_const(next_counter_statement, MirBinaryOp::Sub, 1)?;
    let (updated_counter, copied_next_counter) = assigned_copy(counter_update_statement)?;
    if decremented_counter != counter
        || updated_counter != counter
        || copied_next_counter != next_counter
        || !matches!(body.terminator, Terminator::Goto(target) if target == natural_loop.header)
    {
        return None;
    }

    let defined_locals = [
        condition,
        lhs_remainder,
        lhs_bit,
        rhs_remainder,
        rhs_bit,
        lhs_quotient,
        lhs,
        rhs_quotient,
        rhs,
        lhs_predicate,
        rhs_predicate,
        combined,
        mask,
        selected,
        accumulator,
        next_power,
        power,
        next_counter,
        counter,
    ];

    Some(Candidate {
        op,
        preheader,
        header: natural_loop.header,
        body: body_id,
        exit: control.exit,
        lhs,
        rhs,
        accumulator,
        power,
        rounds,
        scratch: [
            lhs_remainder,
            lhs_bit,
            lhs_quotient,
            rhs_remainder,
            rhs_bit,
            rhs_quotient,
        ],
        defined_locals,
    })
}

fn prove_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    candidate: Candidate,
    exit_facts: &mut Option<LoopExitFacts>,
) -> Result<(), Reject> {
    if candidate
        .mutated_blocks()
        .into_iter()
        .chain([candidate.exit])
        .collect::<HashSet<_>>()
        .len()
        != 4
    {
        return Err(Reject::MissingPreheader);
    }
    if candidate
        .defined_locals
        .into_iter()
        .collect::<HashSet<_>>()
        .len()
        != candidate.defined_locals.len()
        || candidate.defined_locals.into_iter().any(|local| {
            function.locals.get(local).is_none_or(|declaration| {
                declaration.ty != MirType::I32 || declaration.object.is_some()
            })
        })
    {
        return Err(Reject::UnsupportedLocals);
    }
    let exit_facts = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg());
    if candidate
        .defined_locals
        .into_iter()
        .any(|local| exit_facts.is_address_taken(local))
    {
        return Err(Reject::AddressTaken);
    }

    let Some(preheader) = function.blocks.get(candidate.preheader) else {
        return Err(Reject::MissingPreheader);
    };
    if !analyses
        .dom()
        .dominates(candidate.preheader, candidate.header)
    {
        // Cfg predecessors include unreachable blocks. Without dominance, a
        // dead pseudo-preheader could satisfy the constant initialization
        // matcher while the real function entry bypasses that state.
        return Err(Reject::MissingPreheader);
    }
    if analyses.cfg().predecessors(candidate.body) != [candidate.header] {
        // Clearing the old body is valid only when the proven header is its
        // sole entry. Even an unreachable side predecessor is rejected so the
        // transform does not depend on prior unreachable-block cleanup.
        return Err(Reject::SideEntry);
    }
    if candidate.rounds <= 0 {
        return Err(Reject::TripCount);
    }
    if last_direct_i32_const_assignment(preheader, candidate.accumulator) != Some(0)
        || last_direct_i32_const_assignment(preheader, candidate.power) != Some(1)
    {
        return Err(Reject::InitialState);
    }

    // Every loop-defined value except the closed-form accumulator has a
    // different exit value from its entry value. Reject rather than silently
    // exposing the entry value or reconstructing only a subset of those
    // states. Liveness propagation stops across a block that redefines it
    // before use.
    if candidate
        .defined_locals
        .into_iter()
        .filter(|local| *local != candidate.accumulator)
        .any(|local| exit_facts.is_observable_at(candidate.exit, local))
    {
        return Err(Reject::LiveOut);
    }
    Ok(())
}

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
    let [
        lhs_sign,
        lhs_mask,
        lhs_positive,
        rhs_sign,
        rhs_mask,
        rhs_positive,
    ] = candidate.scratch;
    let mut statements = Vec::with_capacity(8);
    for (input, sign, mask, positive) in [
        (candidate.lhs, lhs_sign, lhs_mask, lhs_positive),
        (candidate.rhs, rhs_sign, rhs_mask, rhs_positive),
    ] {
        statements.extend([
            assign_i32_binary(sign, MirBinaryOp::Shr, copy_local(input), const_i32(31)),
            assign_i32_binary(mask, MirBinaryOp::BitXor, copy_local(sign), const_i32(-1)),
            assign_i32_binary(
                positive,
                MirBinaryOp::BitAnd,
                copy_local(input),
                copy_local(mask),
            ),
        ]);
    }
    statements.push(assign_i32_binary(
        candidate.accumulator,
        candidate.op.mir_op(),
        copy_local(lhs_positive),
        copy_local(rhs_positive),
    ));
    if candidate.rounds < I32_DIGITS {
        let mask = ((1u32 << candidate.rounds as u32) - 1) as i32;
        statements.push(assign_i32_binary(
            candidate.accumulator,
            MirBinaryOp::BitAnd,
            copy_local(candidate.accumulator),
            const_i32(mask),
        ));
    }

    if function.blocks.get(candidate.preheader).is_none()
        || function.blocks.get(candidate.header).is_none()
        || function.blocks.get(candidate.body).is_none()
    {
        return Err(CompileError::new(
            "internal error: bitwise digit reduction block disappeared before rewrite",
        ));
    }
    if !matches!(
        function.blocks.get(candidate.preheader).map(|block| &block.terminator),
        Some(Terminator::Goto(target)) if *target == candidate.header
    ) {
        return Err(CompileError::new(
            "internal error: bitwise digit reduction preheader changed before rewrite",
        ));
    }

    // PERF: One accepted loop replaces every iteration's two signed divides,
    // two signed remainders, predicate masking, and backedge with at most eight
    // straight-line integer operations. Arithmetic sign shift plus xor forms
    // `x >= 0 ? -1 : 0` without compare normalization. Reusing proven-dead
    // loop temporaries keeps the local count unchanged; huffman-01 on/off RA
    // validation remains at zero spill, reload, and spill-store.
    let Some(preheader) = function.blocks.get_mut(candidate.preheader) else {
        return Err(CompileError::new(
            "internal error: missing bitwise digit reduction preheader",
        ));
    };
    preheader.statements.extend(statements);
    preheader.terminator = Terminator::Goto(candidate.exit);

    for dead_block in [candidate.header, candidate.body] {
        let Some(block) = function.blocks.get_mut(dead_block) else {
            return Err(CompileError::new(
                "internal error: missing bitwise digit reduction dead block",
            ));
        };
        block.statements.clear();
        block.terminator = Terminator::Unreachable;
    }
    Ok(())
}

fn is_binary_statement(statement: &Statement, expected: MirBinaryOp) -> bool {
    assigned_i32_binary(statement, expected).is_some()
}

fn assign_binary_local_const(
    statement: &Statement,
    expected_op: MirBinaryOp,
    expected_constant: i32,
) -> Option<(LocalId, LocalId)> {
    let (destination, lhs, constant) = assigned_i32_binary_rhs_const(statement, expected_op)?;
    (constant == expected_constant).then_some((destination, operand_local(lhs)?))
}

fn same_unordered_pair(
    lhs: LocalId,
    rhs: LocalId,
    expected_lhs: LocalId,
    expected_rhs: LocalId,
) -> bool {
    (lhs == expected_lhs && rhs == expected_rhs) || (lhs == expected_rhs && rhs == expected_lhs)
}
