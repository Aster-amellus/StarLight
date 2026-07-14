use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::scev::ScevValue;
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::cfg::{EdgeSlot, replace_edge_slot};
use crate::mir::core::expr::place_root_local;
use crate::mir::core::loop_shape::unique_goto_preheader;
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

/// Peels the first control-only iteration of a canonical guarded loop.
///
/// The accepted shape has a known `i = S`, a unit-step `i < U` loop, and a
/// first guard such as `i > S`. The first path reaches a common call block,
/// while the steady-only arm rejoins that same block. Cloning only the call
/// terminator and the scalar latch update preserves the steady loop shape and
/// makes the correlated guard unreachable without cloning its memory work.
pub struct LoopFirstGuardPeel;

const MAX_PEELED_LATCH_STATEMENTS: usize = 4;
const MAX_PEELED_CALL_ARGS: usize = 8;
const MAX_PEELED_CALL_ARG_NODES: usize = 24;

impl MirPass for LoopFirstGuardPeel {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-first-guard-peel",
            "STARLIGHT_DISABLE_LOOP_FIRST_GUARD_PEEL",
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
            |function, analyses, counters| optimize_function(function, analyses, counters),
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

        let Some(seed) = discover_guard_seed(function, natural_loop) else {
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
            counters.reject(PeelReject::MultipleLatches);
            continue;
        }

        match prove_rewrite(function, analyses, natural_loop, seed) {
            Ok(rewrite) => {
                let cloned_latch_statements = rewrite.latch_statements.len();
                apply_rewrite(function, rewrite)?;
                counters.inc("rewrites");
                counters.add("cloned_latch_statements", cloned_latch_statements);
                // AnalysisSnapshot describes the pre-rewrite CFG. Stop after
                // one candidate in this function instead of consuming stale
                // dominance, loop, or SCEV facts.
                return Ok(ChangeSet::cfg());
            }
            Err(reason) => counters.reject(reason),
        }
    }

    Ok(ChangeSet::none())
}

#[derive(Debug, Clone, Copy)]
struct GuardSeed {
    header_cmp: LocalId,
    induction: LocalId,
    upper_bound: i32,
    guard: BasicBlockId,
    guard_cmp: LocalId,
    guard_start: i32,
    false_target: BasicBlockId,
    true_target: BasicBlockId,
}

fn discover_guard_seed(function: &MirFunction, natural_loop: &NaturalLoop) -> Option<GuardSeed> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let header = function.blocks.get(natural_loop.header)?;
    let (header_cmp, header_condition) = single_switch_comparison(header)?;
    let LocalConstComparison {
        op: MirBinaryOp::Lt,
        local: induction,
        constant: upper_bound,
    } = header_condition
    else {
        return None;
    };
    let Terminator::SwitchBool {
        false_target: exit,
        true_target: guard,
        ..
    } = header.terminator
    else {
        return None;
    };
    if loop_blocks.contains(&exit) || !loop_blocks.contains(&guard) {
        return None;
    }

    let guard_block = function.blocks.get(guard)?;
    let (guard_cmp, guard_condition) = single_switch_comparison(guard_block)?;
    let LocalConstComparison {
        op: MirBinaryOp::Gt,
        local: guard_induction,
        constant: guard_start,
    } = guard_condition
    else {
        return None;
    };
    if guard_induction != induction {
        return None;
    }
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = guard_block.terminator
    else {
        return None;
    };
    if !loop_blocks.contains(&false_target) || !loop_blocks.contains(&true_target) {
        return None;
    }

    Some(GuardSeed {
        header_cmp,
        induction,
        upper_bound,
        guard,
        guard_cmp,
        guard_start,
        false_target,
        true_target,
    })
}

#[derive(Debug, Clone, Copy)]
struct LocalConstComparison {
    op: MirBinaryOp,
    local: LocalId,
    constant: i32,
}

fn single_switch_comparison(block: &BasicBlock) -> Option<(LocalId, LocalConstComparison)> {
    let [
        Statement::Assign {
            place: Place::Local(cmp),
            rvalue:
                Rvalue::Binary {
                    op,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                },
        },
    ] = block.statements.as_slice()
    else {
        return None;
    };
    let Terminator::SwitchBool { discr, .. } = &block.terminator else {
        return None;
    };
    if operand_local(discr) != Some(*cmp) {
        return None;
    }

    let comparison =
        if let (Some(local), Some(constant)) = (operand_local(lhs), operand_i32_const(rhs)) {
            LocalConstComparison {
                op: *op,
                local,
                constant,
            }
        } else if let (Some(constant), Some(local)) = (operand_i32_const(lhs), operand_local(rhs)) {
            LocalConstComparison {
                op: invert_comparison(*op),
                local,
                constant,
            }
        } else {
            return None;
        };
    Some((*cmp, comparison))
}

fn invert_comparison(op: MirBinaryOp) -> MirBinaryOp {
    match op {
        MirBinaryOp::Lt => MirBinaryOp::Gt,
        MirBinaryOp::Le => MirBinaryOp::Ge,
        MirBinaryOp::Gt => MirBinaryOp::Lt,
        MirBinaryOp::Ge => MirBinaryOp::Le,
        other => other,
    }
}

#[derive(Debug, Clone)]
struct PeelRewrite {
    preheader: BasicBlockId,
    header: BasicBlockId,
    steady_target: BasicBlockId,
    peeled_call: Terminator,
    latch_statements: Vec<Statement>,
}

fn prove_rewrite(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    seed: GuardSeed,
) -> Result<PeelRewrite, PeelReject> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if loop_blocks.len() != 5 {
        return Err(PeelReject::UnsupportedShape);
    }

    let preheader = unique_goto_preheader(function, analyses.cfg(), natural_loop)
        .ok_or(PeelReject::MissingPreheader)?;
    let add_rec = analyses
        .scev()
        .add_rec(natural_loop.header, seed.induction)
        .ok_or(PeelReject::MissingRecurrence)?;
    if add_rec.latch != natural_loop.latch {
        return Err(PeelReject::UnsupportedShape);
    }
    if add_rec.step != 1 {
        return Err(PeelReject::NonUnitStep);
    }
    let ScevValue::ConstI32(start) = add_rec.start else {
        return Err(PeelReject::UnknownStart);
    };
    // ScalarEvolution currently supplies the candidate start, but this pass
    // uses it as a legality fact. Require the actual last reaching definition
    // in the unique preheader to be that exact constant; an unsupported later
    // definition must not expose an older constant from SCEV's scan.
    if !preheader_defines_constant(function, preheader, seed.induction, start) {
        return Err(PeelReject::UnprovenStart);
    }
    if start != seed.guard_start {
        return Err(PeelReject::GuardMismatch);
    }
    let Some(second_iteration) = start.checked_add(1) else {
        return Err(PeelReject::OverflowRisk);
    };
    if second_iteration >= seed.upper_bound {
        return Err(PeelReject::InsufficientTrips);
    }

    // With a unit positive step and a true-edge fact `i < U`, every executed
    // latch update is at most `(U - 1) + 1 == U`, which is representable for an
    // i32 constant U. This proves both no signed wrap and `i > start` after the
    // peeled update.
    if seed.upper_bound.checked_sub(1).is_none() {
        return Err(PeelReject::OverflowRisk);
    }
    if [seed.induction, seed.header_cmp, seed.guard_cmp]
        .into_iter()
        .any(|local| local_address_is_taken(function, local))
    {
        return Err(PeelReject::AddressTaken);
    }
    if !local_is_only_switch_discriminant(function, natural_loop.header, seed.header_cmp)
        || !local_is_only_switch_discriminant(function, seed.guard, seed.guard_cmp)
    {
        return Err(PeelReject::LiveCondition);
    }

    // `i > start` is false only on the peeled iteration. Therefore the false
    // arm must be the common call and the true arm must be the steady-only work
    // that rejoins it. Accepting the mirrored CFG would invert when `work` runs.
    let work = seed.true_target;
    let common = seed.false_target;
    if !matches!(
        function.blocks.get(work).map(|block| &block.terminator),
        Some(Terminator::Goto(target)) if *target == common
    ) {
        return Err(PeelReject::UnsupportedShape);
    }
    let expected_blocks = HashSet::from([
        natural_loop.header,
        seed.guard,
        work,
        common,
        natural_loop.latch,
    ]);
    if loop_blocks != expected_blocks {
        return Err(PeelReject::UnsupportedShape);
    }

    require_predecessors(
        analyses.cfg(),
        natural_loop.header,
        &[preheader, natural_loop.latch],
    )?;
    require_predecessors(analyses.cfg(), seed.guard, &[natural_loop.header])?;
    require_predecessors(analyses.cfg(), work, &[seed.guard])?;
    require_predecessors(analyses.cfg(), common, &[seed.guard, work])?;
    require_predecessors(analyses.cfg(), natural_loop.latch, &[common])?;
    if !analyses.dom().dominates(common, natural_loop.latch) {
        return Err(PeelReject::UnsupportedShape);
    }

    let common_block = function
        .blocks
        .get(common)
        .ok_or(PeelReject::UnsupportedShape)?;
    if !common_block.statements.is_empty() {
        return Err(PeelReject::UnsafeCall);
    }
    let Terminator::Call {
        args,
        destination: None,
        target,
        ..
    } = &common_block.terminator
    else {
        return Err(PeelReject::UnsafeCall);
    };
    if *target != natural_loop.latch || args.iter().any(operand_contains_move) {
        return Err(PeelReject::UnsafeCall);
    }
    // PERF: The cloned call may rematerialize nested address expressions in
    // its operands. Count MIR operand/place nodes as well as arguments so an
    // artificially compact argument list cannot bypass the growth budget.
    if args.len() > MAX_PEELED_CALL_ARGS || !call_args_fit_growth_budget(args) {
        return Err(PeelReject::GrowthBudget);
    }

    let latch = function
        .blocks
        .get(natural_loop.latch)
        .ok_or(PeelReject::UnsafeLatch)?;
    if !matches!(latch.terminator, Terminator::Goto(target) if target == natural_loop.header)
        || latch.statements.is_empty()
        || latch.statements.len() > MAX_PEELED_LATCH_STATEMENTS
        || !latch
            .statements
            .iter()
            .all(|statement| cloneable_scalar_assignment(function, statement))
    {
        return Err(if latch.statements.len() > MAX_PEELED_LATCH_STATEMENTS {
            PeelReject::GrowthBudget
        } else {
            PeelReject::UnsafeLatch
        });
    }

    let peeled_call = common_block.terminator.clone();
    // The real target is installed after `Arena::next_id()` is known in the
    // rewrite. Keeping the cloned terminator here makes the proof/rewrite split
    // explicit and prevents re-reading a mutated block.

    Ok(PeelRewrite {
        preheader,
        header: natural_loop.header,
        steady_target: work,
        peeled_call,
        latch_statements: latch.statements.clone(),
    })
}

fn preheader_defines_constant(
    function: &MirFunction,
    preheader: BasicBlockId,
    local: LocalId,
    expected: i32,
) -> bool {
    let Some(block) = function.blocks.get(preheader) else {
        return false;
    };
    let Some(definition) = block
        .statements
        .iter()
        .rev()
        .find(|statement| statement_defines_local(statement, local))
    else {
        return false;
    };
    matches!(
        definition,
        Statement::Assign {
            place: Place::Local(actual),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(value))),
        } if *actual == local && *value == expected
    )
}

fn require_predecessors(
    cfg: &Cfg,
    block: BasicBlockId,
    expected: &[BasicBlockId],
) -> Result<(), PeelReject> {
    let mut actual = cfg.predecessors(block).to_vec();
    actual.sort_by_key(|candidate| candidate.raw());
    let mut expected = expected.to_vec();
    expected.sort_by_key(|candidate| candidate.raw());
    (actual == expected)
        .then_some(())
        .ok_or(PeelReject::UnsupportedShape)
}

fn local_is_only_switch_discriminant(
    function: &MirFunction,
    owner: BasicBlockId,
    local: LocalId,
) -> bool {
    for (block_id, block) in function.blocks.iter() {
        if block
            .statements
            .iter()
            .any(|statement| statement_reads_local(statement, local))
        {
            return false;
        }
        if terminator_reads_local(&block.terminator, local) {
            let Some(discr) = switch_discriminant(&block.terminator) else {
                return false;
            };
            if block_id != owner || operand_local(discr) != Some(local) {
                return false;
            }
        }
    }
    true
}

fn switch_discriminant(terminator: &Terminator) -> Option<&Operand> {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => Some(discr),
        Terminator::Goto(_)
        | Terminator::Call { .. }
        | Terminator::Return(_)
        | Terminator::Unreachable => None,
    }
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

fn cloneable_scalar_assignment(function: &MirFunction, statement: &Statement) -> bool {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return false;
    };
    function
        .locals
        .get(*local)
        .is_some_and(|decl| decl.ty == MirType::I32 && scalar_rvalue(function, rvalue))
}

fn scalar_rvalue(function: &MirFunction, rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => scalar_operand(function, operand),
        Rvalue::Unary {
            arg,
            ty: ScalarType::I32,
            ..
        } => scalar_operand(function, arg),
        Rvalue::Binary {
            lhs,
            rhs,
            ty: ScalarType::I32,
            ..
        } => scalar_operand(function, lhs) && scalar_operand(function, rhs),
        Rvalue::Cast {
            arg,
            from: ScalarType::I32,
            to: ScalarType::I32,
        } => scalar_operand(function, arg),
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => false,
    }
}

fn scalar_operand(function: &MirFunction, operand: &Operand) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(_)) => true,
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => function
                .locals
                .get(*local)
                .is_some_and(|decl| decl.ty == MirType::I32),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
        },
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => false,
    }
}

fn operand_contains_move(operand: &Operand) -> bool {
    match operand {
        Operand::Move(_) => true,
        Operand::Copy(place) => place_contains_move(place),
        Operand::Const(_) => false,
    }
}

fn call_args_fit_growth_budget(args: &[Operand]) -> bool {
    let mut remaining = MAX_PEELED_CALL_ARG_NODES;
    args.iter()
        .all(|operand| consume_operand_node_budget(operand, &mut remaining))
}

fn consume_operand_node_budget(operand: &Operand, remaining: &mut usize) -> bool {
    if !consume_node(remaining) {
        return false;
    }
    match operand {
        Operand::Copy(place) | Operand::Move(place) => consume_place_node_budget(place, remaining),
        Operand::Const(_) => true,
    }
}

fn consume_place_node_budget(place: &Place, remaining: &mut usize) -> bool {
    if !consume_node(remaining) {
        return false;
    }
    match place {
        Place::Index { base, index, .. } => {
            consume_place_node_budget(base, remaining)
                && consume_operand_node_budget(index, remaining)
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => true,
    }
}

fn consume_node(remaining: &mut usize) -> bool {
    let Some(next) = remaining.checked_sub(1) else {
        return false;
    };
    *remaining = next;
    true
}

fn place_contains_move(place: &Place) -> bool {
    match place {
        Place::Index { base, index, .. } => {
            place_contains_move(base) || operand_contains_move(index)
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => false,
    }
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

fn operand_i32_const(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn apply_rewrite(function: &mut MirFunction, mut rewrite: PeelRewrite) -> Result<(), CompileError> {
    let peeled_latch = function.blocks.next_id();
    if !replace_edge_slot(&mut rewrite.peeled_call, EdgeSlot::CallNormal, peeled_latch) {
        return Err(CompileError::new(
            "internal error: peeled loop call lost its continuation edge",
        ));
    }

    let mut header_terminator = function
        .blocks
        .get(rewrite.header)
        .ok_or_else(|| CompileError::new("internal error: missing peeled loop header"))?
        .terminator
        .clone();
    if !replace_edge_slot(
        &mut header_terminator,
        EdgeSlot::SwitchTrue,
        rewrite.steady_target,
    ) {
        return Err(CompileError::new(
            "internal error: peeled loop header lost its continue edge",
        ));
    }
    // Preflight every arena lookup before the first mutation. The proof and
    // rewrite run back-to-back on one function, so these IDs cannot disappear;
    // keeping the error boundary transactional still prevents a malformed IR
    // from being returned if that invariant is ever broken.
    if function.blocks.get(rewrite.header).is_none() {
        return Err(CompileError::new(
            "internal error: missing peeled loop header during rewrite",
        ));
    }
    if function.blocks.get(rewrite.preheader).is_none() {
        return Err(CompileError::new(
            "internal error: missing peeled loop preheader during rewrite",
        ));
    }

    // PERF: Duplicate only one call edge and at most four scalar latch
    // assignments. The SCEV, trip, overflow, and exact-CFG proofs above make
    // the first guard dead on the steady path, saving one hot compare/branch
    // per iteration without cloning the guarded memory work or extending its
    // live ranges.
    let Some(header) = function.blocks.get_mut(rewrite.header) else {
        return Err(CompileError::new(
            "internal error: missing peeled loop header during rewrite",
        ));
    };
    header.terminator = header_terminator;

    let Some(preheader) = function.blocks.get_mut(rewrite.preheader) else {
        return Err(CompileError::new(
            "internal error: missing peeled loop preheader during rewrite",
        ));
    };
    preheader.terminator = rewrite.peeled_call;

    // `Arena::push` returns `next_id()` by construction, so the call edge
    // installed above already names this block without a fallible post-check.
    let _inserted = function.blocks.push(BasicBlock {
        statements: rewrite.latch_statements,
        terminator: Terminator::Goto(rewrite.header),
    });
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum PeelReject {
    MultipleLatches,
    UnsupportedShape,
    MissingPreheader,
    MissingRecurrence,
    NonUnitStep,
    UnknownStart,
    UnprovenStart,
    GuardMismatch,
    InsufficientTrips,
    OverflowRisk,
    AddressTaken,
    LiveCondition,
    UnsafeCall,
    UnsafeLatch,
    GrowthBudget,
}

impl RejectReason for PeelReject {
    fn class(self) -> RejectClass {
        match self {
            Self::InsufficientTrips | Self::GrowthBudget => RejectClass::Profitability,
            Self::MultipleLatches
            | Self::UnsupportedShape
            | Self::MissingPreheader
            | Self::MissingRecurrence
            | Self::NonUnitStep
            | Self::UnknownStart
            | Self::UnprovenStart
            | Self::GuardMismatch
            | Self::OverflowRisk
            | Self::AddressTaken
            | Self::LiveCondition
            | Self::UnsafeCall
            | Self::UnsafeLatch => RejectClass::Capability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::MultipleLatches => "rejected_multiple_latches",
            Self::UnsupportedShape => "rejected_shape",
            Self::MissingPreheader => "rejected_preheader",
            Self::MissingRecurrence => "rejected_recurrence",
            Self::NonUnitStep => "rejected_non_unit_step",
            Self::UnknownStart => "rejected_unknown_start",
            Self::UnprovenStart => "rejected_start_definition",
            Self::GuardMismatch => "rejected_guard_mismatch",
            Self::InsufficientTrips => "rejected_insufficient_trips",
            Self::OverflowRisk => "rejected_overflow",
            Self::AddressTaken => "rejected_address_taken",
            Self::LiveCondition => "rejected_live_condition",
            Self::UnsafeCall => "rejected_call_shape",
            Self::UnsafeLatch => "rejected_latch_shape",
            Self::GrowthBudget => "rejected_growth_budget",
        }
    }
}
