use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::scev::ScevValue;
use crate::mir::core::expr::{
    assign_i32_binary, assigned_copy, assigned_i32_binary, assigned_i32_binary_locals,
    assigned_i32_binary_rhs_const, assigned_i32_unary_local, const_i32,
    copied_local as operand_local, copy_local, last_direct_i32_const_assignment,
};
use crate::mir::core::loop_facts::{LoopExitFacts, LoopValueContract};
use crate::mir::core::loop_shape::{CountedLoop, LoopConditionForm, LoopSimplifyForm};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType, Operand,
    Place, Statement, Terminator,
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
            Self::MissingPreheader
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
    // The loop makes these six values dead on exit. Reusing them for the
    // summary avoids adding six independent locals for the mask chain.
    scratch: [LocalId; 6],
    defined_locals: Vec<LocalId>,
}

struct DigitBody {
    op: DigitOp,
    lhs: LocalId,
    rhs: LocalId,
    accumulator: LocalId,
    power: LocalId,
    scratch: [LocalId; 6],
    defined_locals: Vec<LocalId>,
}

#[derive(Clone, Copy)]
struct DigitLane {
    input: LocalId,
    predicate: LocalId,
    remainder_index: usize,
    quotient_index: usize,
    input_update_index: usize,
    predicate_index: usize,
}

impl Candidate {
    fn mutated_blocks(&self) -> [BasicBlockId; 3] {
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

        let Some(form) = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop) else {
            continue;
        };
        let Some(candidate) = discover_candidate(function, analyses, natural_loop, &form) else {
            continue;
        };
        counters.inc("candidates_seen");

        let values = LoopExitFacts::get_or_compute(&mut exit_facts, function, analyses.cfg())
            .contract(function, form.region(), form.header())?;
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

    if candidates.is_empty() {
        return Ok(ChangeSet::none());
    }

    for candidate in &candidates {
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
    is_digit_body_prefilter(body)
        && matches!(body.terminator, Terminator::Goto(target) if target == natural_loop.header)
        && analyses.cfg().predecessors(latch) != [natural_loop.header]
}

fn has_structural_candidate(function: &MirFunction) -> bool {
    function
        .blocks
        .iter()
        .any(|(_, block)| is_digit_body_prefilter(block))
}

fn discover_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    form: &LoopSimplifyForm,
) -> Option<Candidate> {
    let latch = form.latch();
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
    let preheader = form.preheader();
    let control = analyses.counted_loop(function, natural_loop)?;
    if control.preheader != preheader
        || control.header != form.header()
        || control.body != body_id
        || control.latch != body_id
        || form.unique_plain_goto_latch(function) != Some(body_id)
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
    let digit = match_digit_body(body, condition, counter, &control)?;

    Some(Candidate {
        op: digit.op,
        preheader,
        header: natural_loop.header,
        body: body_id,
        exit: control.exit,
        lhs: digit.lhs,
        rhs: digit.rhs,
        accumulator: digit.accumulator,
        power: digit.power,
        rounds,
        scratch: digit.scratch,
        defined_locals: digit.defined_locals,
    })
}

fn match_digit_body(
    body: &BasicBlock,
    condition: LocalId,
    counter: LocalId,
    control: &CountedLoop,
) -> Option<DigitBody> {
    let statements = body.statements.as_slice();
    let remainders = statements
        .iter()
        .enumerate()
        .filter_map(|(index, statement)| {
            assign_binary_local_const(statement, MirBinaryOp::Rem, 2)
                .map(|(remainder, input)| (index, remainder, input))
        })
        .collect::<Vec<_>>();
    let [
        (lhs_remainder_index, lhs_remainder, lhs),
        (rhs_remainder_index, rhs_remainder, rhs),
    ] = remainders.as_slice()
    else {
        return None;
    };
    if lhs == rhs {
        return None;
    }
    let lhs_lane = match_digit_lane(statements, *lhs_remainder_index, *lhs_remainder, *lhs)?;
    let rhs_lane = match_digit_lane(statements, *rhs_remainder_index, *rhs_remainder, *rhs)?;

    let (combine_index, (combined, op)) = unique_statement_match(statements, |statement| {
        let (destination, op, first, second) = assigned_i32_binary_locals(statement)?;
        let op = match op {
            MirBinaryOp::BitAnd => DigitOp::And,
            MirBinaryOp::BitOr => DigitOp::Or,
            _ => return None,
        };
        same_unordered_pair(first, second, lhs_lane.predicate, rhs_lane.predicate)
            .then_some((destination, op))
    })?;
    let (mask_index, mask) = unique_statement_match(statements, |statement| {
        let (destination, negated) =
            assigned_i32_unary_local(statement, crate::mir::MirUnaryOp::Neg)?;
        (negated == combined).then_some(destination)
    })?;
    let (selected_index, (selected, power)) = unique_statement_match(statements, |statement| {
        let (destination, op, lhs, rhs) = assigned_i32_binary_locals(statement)?;
        if op != MirBinaryOp::BitAnd {
            return None;
        }
        if lhs == mask && rhs != mask {
            Some((destination, rhs))
        } else if rhs == mask && lhs != mask {
            Some((destination, lhs))
        } else {
            None
        }
    })?;
    let (accumulate_index, accumulator) = unique_statement_match(statements, |statement| {
        let (destination, op, lhs, rhs) = assigned_i32_binary_locals(statement)?;
        (op == MirBinaryOp::Add
            && destination != selected
            && ((lhs == destination && rhs == selected) || (rhs == destination && lhs == selected)))
            .then_some(destination)
    })?;
    let (shift_index, next_power) = unique_statement_match(statements, |statement| {
        let (destination, shifted) = assign_binary_local_const(statement, MirBinaryOp::Shl, 1)?;
        (shifted == power).then_some(destination)
    })?;
    let (power_update_index, _) = unique_statement_match(statements, |statement| {
        let (destination, source) = assigned_copy(statement)?;
        (destination == power && source == next_power).then_some(())
    })?;

    if lhs_lane.remainder_index >= lhs_lane.predicate_index
        || lhs_lane.remainder_index >= lhs_lane.input_update_index
        || lhs_lane.quotient_index >= lhs_lane.input_update_index
        || rhs_lane.remainder_index >= rhs_lane.predicate_index
        || rhs_lane.remainder_index >= rhs_lane.input_update_index
        || rhs_lane.quotient_index >= rhs_lane.input_update_index
        || lhs_lane.predicate_index >= combine_index
        || rhs_lane.predicate_index >= combine_index
        || combine_index >= mask_index
        || mask_index >= selected_index
        || selected_index >= accumulate_index
        || selected_index >= shift_index
        || shift_index >= power_update_index
    {
        return None;
    }

    let mut required = vec![
        lhs_lane.remainder_index,
        lhs_lane.quotient_index,
        lhs_lane.input_update_index,
        lhs_lane.predicate_index,
        rhs_lane.remainder_index,
        rhs_lane.quotient_index,
        rhs_lane.input_update_index,
        rhs_lane.predicate_index,
        combine_index,
        mask_index,
        selected_index,
        accumulate_index,
        shift_index,
        power_update_index,
    ];
    required.extend(control.induction_update_statements.iter().copied());
    let required_set = required.iter().copied().collect::<HashSet<_>>();
    if required_set.len() != required.len()
        || required_set.iter().any(|index| *index >= statements.len())
    {
        return None;
    }

    let mut defined = HashSet::from([condition]);
    for (index, statement) in statements.iter().enumerate() {
        let Statement::Assign {
            place: Place::Local(destination),
            ..
        } = statement
        else {
            return None;
        };
        if !defined.insert(*destination)
            || (!required_set.contains(&index) && assigned_copy(statement).is_none())
        {
            return None;
        }
    }
    if !defined.contains(&counter) {
        return None;
    }

    let essential = HashSet::from([
        condition,
        counter,
        lhs_lane.input,
        rhs_lane.input,
        accumulator,
        power,
    ]);
    let mut scratch = defined
        .iter()
        .copied()
        .filter(|local| !essential.contains(local))
        .collect::<Vec<_>>();
    scratch.sort_by_key(|local| local.raw());
    let scratch: [LocalId; 6] = scratch.get(..6)?.try_into().ok()?;
    let mut defined_locals = defined.into_iter().collect::<Vec<_>>();
    defined_locals.sort_by_key(|local| local.raw());

    Some(DigitBody {
        op,
        lhs: lhs_lane.input,
        rhs: rhs_lane.input,
        accumulator,
        power,
        scratch,
        defined_locals,
    })
}

fn match_digit_lane(
    statements: &[Statement],
    remainder_index: usize,
    remainder: LocalId,
    input: LocalId,
) -> Option<DigitLane> {
    let (quotient_index, quotient) = unique_statement_match(statements, |statement| {
        let (destination, divided) = assign_binary_local_const(statement, MirBinaryOp::Div, 2)?;
        (divided == input).then_some(destination)
    })?;
    let (input_update_index, _) = unique_statement_match(statements, |statement| {
        let (destination, source) = assigned_copy(statement)?;
        (destination == input && source == quotient).then_some(())
    })?;
    let (predicate_index, predicate) = unique_statement_match(statements, |statement| {
        assigned_local_eq_const(statement, remainder, 1)
    })?;
    Some(DigitLane {
        input,
        predicate,
        remainder_index,
        quotient_index,
        input_update_index,
        predicate_index,
    })
}

fn unique_statement_match<T>(
    statements: &[Statement],
    mut matcher: impl FnMut(&Statement) -> Option<T>,
) -> Option<(usize, T)> {
    let mut found = None;
    for (index, statement) in statements.iter().enumerate() {
        if let Some(value) = matcher(statement) {
            if found.is_some() {
                return None;
            }
            found = Some((index, value));
        }
    }
    found
}

fn assigned_local_eq_const(
    statement: &Statement,
    local: LocalId,
    constant: i32,
) -> Option<LocalId> {
    let (destination, lhs, rhs) = assigned_i32_binary(statement, MirBinaryOp::Eq)?;
    ((operand_local(lhs) == Some(local)
        && matches!(rhs, Operand::Const(crate::hir::ConstValue::I32(value)) if *value == constant))
        || (operand_local(rhs) == Some(local)
            && matches!(lhs, Operand::Const(crate::hir::ConstValue::I32(value)) if *value == constant)))
    .then_some(destination)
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
    {
        return Err(Reject::MissingPreheader);
    }
    if candidate
        .defined_locals
        .iter()
        .copied()
        .collect::<HashSet<_>>()
        .len()
        != candidate.defined_locals.len()
        || candidate.defined_locals.iter().copied().any(|local| {
            function.locals.get(local).is_none_or(|declaration| {
                declaration.ty != MirType::I32 || declaration.object.is_some()
            })
        })
    {
        return Err(Reject::UnsupportedLocals);
    }
    if candidate
        .defined_locals
        .iter()
        .copied()
        .any(|local| values.is_address_exposed(local))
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

fn is_digit_body_prefilter(block: &BasicBlock) -> bool {
    matches!(block.terminator, Terminator::Goto(_))
        && block
            .statements
            .iter()
            .filter(|statement| is_binary_statement(statement, MirBinaryOp::Rem))
            .count()
            >= 2
        && block
            .statements
            .iter()
            .filter(|statement| is_binary_statement(statement, MirBinaryOp::Div))
            .count()
            >= 2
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
