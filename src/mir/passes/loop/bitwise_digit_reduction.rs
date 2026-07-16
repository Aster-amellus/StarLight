use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::NaturalLoop;
use crate::mir::core::expr::place_root_local;
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::visit::{
    statement_defines_local, statement_reads_local, terminator_reads_local,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

/// Replaces an exact 32-round signed binary-digit AND/OR reduction with its
/// full-width scalar closed form.
///
/// Signed SysY remainder is the important semantic boundary: a negative value
/// produces remainders 0 or -1 while repeatedly dividing by two, so
/// `remainder == 1` contributes no bits. The original loop therefore computes
/// the requested bitwise operation after mapping each negative input to zero;
/// it is not equivalent to an unconditional bitwise operation on the inputs.
pub struct LoopBitwiseDigitReduction;

const EXACT_ROUNDS: i32 = 32;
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
            let analyses = ctx.snapshot_function(function, AnalysisUsage::loops());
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
    counter: LocalId,
    accumulator: LocalId,
    power: LocalId,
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
    let mut seen_headers = HashSet::new();
    let mut occupied_blocks = HashSet::new();
    let mut candidates = Vec::new();

    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        if !seen_headers.insert(natural_loop.header) {
            continue;
        }

        if has_body_side_entry(function, analyses, natural_loop) {
            counters.reject(Reject::SideEntry);
            continue;
        }

        let Some(candidate) = discover_candidate(function, analyses, natural_loop) else {
            continue;
        };
        counters.inc("candidates_seen");

        if analyses
            .loops()
            .loops
            .iter()
            .filter(|other| other.header == natural_loop.header)
            .count()
            != 1
        {
            counters.reject(Reject::MultipleLatches);
            continue;
        }

        if let Err(reason) = prove_candidate(function, analyses, candidate) {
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
        candidates.len() * EXACT_ROUNDS as usize,
    );
    Ok(ChangeSet::cfg())
}

fn has_body_side_entry(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
) -> bool {
    if natural_loop.header == natural_loop.latch {
        return false;
    }
    let Some(body) = function.blocks.get(natural_loop.latch) else {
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
        && analyses.cfg().predecessors(natural_loop.latch) != [natural_loop.header]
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
    if natural_loop.blocks.len() != 2 || natural_loop.header == natural_loop.latch {
        return None;
    }
    let header = function.blocks.get(natural_loop.header)?;
    let body_id = natural_loop.latch;
    let body = function.blocks.get(body_id)?;
    if !natural_loop.blocks.contains(&natural_loop.header)
        || !natural_loop.blocks.contains(&body_id)
    {
        return None;
    }
    let preheader = unique_goto_preheader(function, analyses.cfg(), natural_loop)?;
    let [condition_statement] = header.statements.as_slice() else {
        return None;
    };
    let (condition, counter) = assign_binary_local_const(condition_statement, MirBinaryOp::Ne, 0)?;
    let Terminator::SwitchBool {
        discr,
        false_target: exit,
        true_target,
    } = &header.terminator
    else {
        return None;
    };
    if operand_local(discr) != Some(condition) || *true_target != body_id {
        return None;
    }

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
    let (lhs_bit, copied_lhs_remainder) = assign_copy(lhs_bit_statement)?;
    if copied_lhs_remainder != lhs_remainder {
        return None;
    }
    let (rhs_remainder, rhs) =
        assign_binary_local_const(rhs_remainder_statement, MirBinaryOp::Rem, 2)?;
    let (rhs_bit, copied_rhs_remainder) = assign_copy(rhs_bit_statement)?;
    if copied_rhs_remainder != rhs_remainder {
        return None;
    }

    let (lhs_quotient, divided_lhs) =
        assign_binary_local_const(lhs_quotient_statement, MirBinaryOp::Div, 2)?;
    let (updated_lhs, copied_lhs_quotient) = assign_copy(lhs_update_statement)?;
    if divided_lhs != lhs || updated_lhs != lhs || copied_lhs_quotient != lhs_quotient {
        return None;
    }
    let (rhs_quotient, divided_rhs) =
        assign_binary_local_const(rhs_quotient_statement, MirBinaryOp::Div, 2)?;
    let (updated_rhs, copied_rhs_quotient) = assign_copy(rhs_update_statement)?;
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
        assign_binary_locals(combine_statement)?;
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

    let (mask, negated) = assign_unary_local(mask_statement, crate::mir::MirUnaryOp::Neg)?;
    if negated != combined {
        return None;
    }
    let (selected, selected_op, selected_lhs, selected_rhs) =
        assign_binary_locals(selected_statement)?;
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
        assign_binary_locals(accumulate_statement)?;
    if accumulate_op != MirBinaryOp::Add
        || !same_unordered_pair(accumulate_lhs, accumulate_rhs, accumulator, selected)
    {
        return None;
    }

    let (next_power, shifted_power) =
        assign_binary_local_const(next_power_statement, MirBinaryOp::Shl, 1)?;
    let (updated_power, copied_next_power) = assign_copy(power_update_statement)?;
    if shifted_power != power || updated_power != power || copied_next_power != next_power {
        return None;
    }
    let (next_counter, decremented_counter) =
        assign_binary_local_const(next_counter_statement, MirBinaryOp::Sub, 1)?;
    let (updated_counter, copied_next_counter) = assign_copy(counter_update_statement)?;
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
        exit: *exit,
        lhs,
        rhs,
        counter,
        accumulator,
        power,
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
    if candidate
        .defined_locals
        .into_iter()
        .any(|local| local_address_is_taken(function, local))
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
    if last_direct_i32_assignment(preheader, candidate.counter) != Some(EXACT_ROUNDS) {
        return Err(Reject::TripCount);
    }
    if last_direct_i32_assignment(preheader, candidate.accumulator) != Some(0)
        || last_direct_i32_assignment(preheader, candidate.power) != Some(1)
    {
        return Err(Reject::InitialState);
    }

    // Every loop-defined value except the closed-form accumulator has a
    // different exit value from its entry value. Reject rather than silently
    // exposing the entry value or reconstructing only a subset of those
    // states. The path walk stops at the first redefining statement.
    if candidate
        .defined_locals
        .into_iter()
        .filter(|local| *local != candidate.accumulator)
        .any(|local| local_read_before_def_from(function, candidate.exit, local))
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
    let statements = vec![
        assign_binary(
            lhs_sign,
            MirBinaryOp::Shr,
            copy_local(candidate.lhs),
            const_i32(31),
        ),
        assign_binary(
            lhs_mask,
            MirBinaryOp::BitXor,
            copy_local(lhs_sign),
            const_i32(-1),
        ),
        assign_binary(
            lhs_positive,
            MirBinaryOp::BitAnd,
            copy_local(candidate.lhs),
            copy_local(lhs_mask),
        ),
        assign_binary(
            rhs_sign,
            MirBinaryOp::Shr,
            copy_local(candidate.rhs),
            const_i32(31),
        ),
        assign_binary(
            rhs_mask,
            MirBinaryOp::BitXor,
            copy_local(rhs_sign),
            const_i32(-1),
        ),
        assign_binary(
            rhs_positive,
            MirBinaryOp::BitAnd,
            copy_local(candidate.rhs),
            copy_local(rhs_mask),
        ),
        assign_binary(
            candidate.accumulator,
            candidate.op.mir_op(),
            copy_local(lhs_positive),
            copy_local(rhs_positive),
        ),
    ];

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

    // PERF: One accepted loop replaces 32 iterations of two signed divides,
    // two signed remainders, predicate masking, and a backedge with seven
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
    matches!(
        statement,
        Statement::Assign {
            rvalue: Rvalue::Binary { op, ty: ScalarType::I32, .. },
            ..
        } if *op == expected
    )
}

fn assign_binary_local_const(
    statement: &Statement,
    expected_op: MirBinaryOp,
    expected_constant: i32,
) -> Option<(LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Binary {
                op,
                lhs,
                rhs: Operand::Const(ConstValue::I32(constant)),
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    (*op == expected_op && *constant == expected_constant)
        .then_some((*destination, operand_local(lhs)?))
}

fn assign_binary_locals(statement: &Statement) -> Option<(LocalId, MirBinaryOp, LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    Some((*destination, *op, operand_local(lhs)?, operand_local(rhs)?))
}

fn assign_unary_local(
    statement: &Statement,
    expected_op: crate::mir::MirUnaryOp,
) -> Option<(LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue:
            Rvalue::Unary {
                op,
                arg,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    (*op == expected_op).then_some((*destination, operand_local(arg)?))
}

fn assign_copy(statement: &Statement) -> Option<(LocalId, LocalId)> {
    let Statement::Assign {
        place: Place::Local(destination),
        rvalue: Rvalue::Use(source),
    } = statement
    else {
        return None;
    };
    Some((*destination, operand_local(source)?))
}

fn same_unordered_pair(
    lhs: LocalId,
    rhs: LocalId,
    expected_lhs: LocalId,
    expected_rhs: LocalId,
) -> bool {
    (lhs == expected_lhs && rhs == expected_rhs) || (lhs == expected_rhs && rhs == expected_lhs)
}

fn last_direct_i32_assignment(block: &crate::mir::BasicBlock, local: LocalId) -> Option<i32> {
    for statement in block.statements.iter().rev() {
        if !statement_defines_local(statement, local) {
            continue;
        }
        return match statement {
            Statement::Assign {
                place: Place::Local(destination),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(value))),
            } if *destination == local => Some(*value),
            Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => None,
        };
    }
    None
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
            continue;
        }
        push_successors(&block.terminator, &mut stack);
    }
    false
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
