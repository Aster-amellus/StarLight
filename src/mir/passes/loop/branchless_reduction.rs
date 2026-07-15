use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::Cfg;
use crate::mir::core::expr::{binary_i32, copy_local, unary_i32};
use crate::mir::core::liveness::IntegerPressureAnalysis;
use crate::mir::core::visit::{visit_statement_use_locals, visit_terminator_use_locals};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, MirUnaryOp, Operand, Place, Rvalue, Statement, Terminator,
};

/// If-converts a strict two-condition integer reduction inside a natural loop.
///
/// The accepted CFG is either `p && q` or `p || q`, with a single conditional
/// `acc += value` update. Both predicates must already be pure i32 comparisons.
/// This intentionally does not speculate loads, calls, division, or arbitrary
/// branch bodies.
pub struct LoopBranchlessReduction;

// PERF: GreedyRA exposes 25 allocatable integer registers. The rewrite adds
// three short-lived mask values, so admit only loops whose existing peak leaves
// one further register for address lowering and later Machine combines.
const MAX_EXISTING_INTEGER_PRESSURE: usize = 21;

impl MirPass for LoopBranchlessReduction {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-branchless-reduction",
            "STARLIGHT_DISABLE_LOOP_BRANCHLESS_REDUCTION",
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
            // PERF: Dominator/loop-nest construction is materially more
            // expensive than this exact scalar/CFG prefilter. No-op fixed
            // point rounds therefore avoid requesting any loop analysis.
            if !has_structural_candidate(function) {
                continue;
            }
            counters.inc("functions_analyzed");
            let analyses = ctx.snapshot_function(function, AnalysisUsage::loop_nest());
            let change = optimize_function(function, &analyses, &mut counters)?;
            total_change = total_change.union(change);
        }

        counters.record(self.info().name, ctx);
        Ok(total_change.preserved())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShortCircuitKind {
    And,
    Or,
}

impl ShortCircuitKind {
    const fn combine_op(self) -> MirBinaryOp {
        match self {
            Self::And => MirBinaryOp::BitAnd,
            Self::Or => MirBinaryOp::BitOr,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reject {
    ControlShape,
    NotMustExecute,
    PredicateShape,
    ReductionShape,
    AddressTaken,
    Pressure,
    Overlap,
}

impl RejectReason for Reject {
    fn class(self) -> RejectClass {
        match self {
            Self::Pressure => RejectClass::Profitability,
            Self::ControlShape
            | Self::NotMustExecute
            | Self::PredicateShape
            | Self::ReductionShape
            | Self::AddressTaken
            | Self::Overlap => RejectClass::Capability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::ControlShape => "rejected_control_shape",
            Self::NotMustExecute => "rejected_not_must_execute",
            Self::PredicateShape => "rejected_predicate_shape",
            Self::ReductionShape => "rejected_reduction_shape",
            Self::AddressTaken => "rejected_address_taken",
            Self::Pressure => "rejected_pressure",
            Self::Overlap => "rejected_overlap",
        }
    }
}

#[derive(Clone)]
struct Candidate {
    kind: ShortCircuitKind,
    first: BasicBlockId,
    second: BasicBlockId,
    update: BasicBlockId,
    join: BasicBlockId,
    first_condition: LocalId,
    second_condition: LocalId,
    second_comparison: Statement,
    accumulator: LocalId,
    contribution: Operand,
}

impl Candidate {
    fn blocks(&self) -> [BasicBlockId; 4] {
        [self.first, self.second, self.update, self.join]
    }
}

#[derive(Clone)]
struct Reduction {
    accumulator: LocalId,
    contribution: Operand,
}

#[derive(Default)]
struct LocalCounts {
    defs: Vec<usize>,
    uses: Vec<usize>,
}

impl LocalCounts {
    fn build(function: &MirFunction) -> Self {
        let mut counts = Self {
            defs: vec![0; function.locals.len()],
            uses: vec![0; function.locals.len()],
        };
        for (_, block) in function.blocks.iter() {
            for statement in &block.statements {
                if let Some(local) = statement_local_def(statement) {
                    increment(&mut counts.defs, local);
                }
                visit_statement_use_locals(statement, &mut |local| {
                    increment(&mut counts.uses, local);
                });
            }
            if let Terminator::Call {
                destination: Some(Place::Local(local)),
                ..
            } = &block.terminator
            {
                increment(&mut counts.defs, *local);
            }
            visit_terminator_use_locals(&block.terminator, &mut |local| {
                increment(&mut counts.uses, local);
            });
        }
        counts
    }

    fn is_single_def_single_use(&self, local: LocalId) -> bool {
        self.defs.get(local.raw() as usize) == Some(&1)
            && self.uses.get(local.raw() as usize) == Some(&1)
    }
}

fn increment(counts: &mut [usize], local: LocalId) {
    if let Some(slot) = counts.get_mut(local.raw() as usize) {
        *slot = slot.saturating_add(1);
    }
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let cfg = analyses.cfg();
    let dom = analyses.dom();
    let loops = analyses.loops();
    let loop_nest = analyses.loop_nest();
    let counts = LocalCounts::build(function);
    let address_taken = address_taken_locals(function);
    let mut candidates = Vec::new();
    let mut occupied = BTreeSet::new();
    let mut seen_heads = BTreeSet::new();
    let mut pressure_by_loop = BTreeMap::new();
    let mut pressure_analysis = None;

    for (loop_id, natural_loop) in loops.loops.iter().enumerate() {
        counters.inc("loops_seen");
        // NaturalLoop records one backedge at a time. Requiring the unique,
        // innermost owner prevents a cold nested side path or one arm of a
        // multi-latch loop from being treated as the steady-state loop body.
        if !loop_nest.is_innermost(loop_id) {
            counters.inc("loops_rejected_non_innermost");
            continue;
        }
        if loop_nest.loops_for_header(natural_loop.header).len() != 1 {
            counters.inc("loops_rejected_multiple_latches");
            continue;
        }
        let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
        let mut blocks = natural_loop.blocks.clone();
        blocks.sort_by_key(|block| block.raw());

        for first in blocks {
            if !is_two_level_candidate_head(function, first) || !seen_heads.insert(first) {
                continue;
            }
            counters.inc("candidates_seen");
            let candidate = match match_candidate(
                function,
                cfg,
                dom,
                &address_taken,
                &counts,
                natural_loop,
                &loop_blocks,
                first,
            ) {
                Ok(candidate) => candidate,
                Err(reject) => {
                    counters.reject(reject);
                    continue;
                }
            };
            if candidate
                .blocks()
                .iter()
                .any(|block| occupied.contains(block))
            {
                counters.reject(Reject::Overlap);
                continue;
            }
            // PERF: IntegerPressureAnalysis solves whole-function liveness.
            // Delay it until every legality check succeeds, solve it once per
            // function, and cache each loop query. A no-op fixed-point round
            // therefore performs no pressure solve.
            let pressure = if let Some(pressure) = pressure_by_loop.get(&loop_id) {
                *pressure
            } else {
                counters.inc("pressure_checks");
                let analysis = pressure_analysis.get_or_insert_with(|| {
                    counters.inc("pressure_solves");
                    IntegerPressureAnalysis::new(function, cfg)
                });
                let pressure = analysis.peak_in_blocks(function, &loop_blocks);
                pressure_by_loop.insert(loop_id, pressure);
                pressure
            };
            if pressure > MAX_EXISTING_INTEGER_PRESSURE {
                counters.reject(Reject::Pressure);
                continue;
            }
            occupied.extend(candidate.blocks());
            candidates.push(candidate);
        }
    }

    if candidates.is_empty() {
        return Ok(ChangeSet::none());
    }

    for candidate in candidates {
        apply_candidate(function, candidate)?;
        counters.inc("rewrites");
        counters.add("branches_removed", 2);
    }
    Ok(ChangeSet::cfg().union(ChangeSet::locals()))
}

fn has_structural_candidate(function: &MirFunction) -> bool {
    let cfg = Cfg::new(function);
    let counts = LocalCounts::build(function);
    let address_taken = address_taken_locals(function);
    function.blocks.iter().any(|(first, _)| {
        is_two_level_candidate_head(function, first)
            && match_structural_candidate(function, &cfg, &address_taken, &counts, first).is_ok()
    })
}

fn is_two_level_candidate_head(function: &MirFunction, first: BasicBlockId) -> bool {
    let Some(BasicBlock {
        terminator:
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            },
        ..
    }) = function.blocks.get(first)
    else {
        return false;
    };
    [*false_target, *true_target].iter().any(|target| {
        function
            .blocks
            .get(*target)
            .is_some_and(|block| matches!(block.terminator, Terminator::SwitchBool { .. }))
    })
}

fn match_candidate(
    function: &MirFunction,
    cfg: &crate::mir::analysis::Cfg,
    dom: &crate::mir::analysis::DominatorTree,
    address_taken: &HashSet<LocalId>,
    counts: &LocalCounts,
    natural_loop: &crate::mir::analysis::NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    first: BasicBlockId,
) -> Result<Candidate, Reject> {
    let candidate = match_structural_candidate(function, cfg, address_taken, counts, first)?;
    if !candidate
        .blocks()
        .iter()
        .all(|block| loop_blocks.contains(block))
    {
        return Err(Reject::ControlShape);
    }
    if candidate.join != natural_loop.latch
        || !dom.dominates(first, natural_loop.latch)
        || !matches!(
            function
                .blocks
                .get(natural_loop.latch)
                .map(|block| &block.terminator),
            Some(Terminator::Goto(target)) if *target == natural_loop.header
        )
    {
        return Err(Reject::NotMustExecute);
    }
    Ok(candidate)
}

fn match_structural_candidate(
    function: &MirFunction,
    cfg: &Cfg,
    address_taken: &HashSet<LocalId>,
    counts: &LocalCounts,
    first: BasicBlockId,
) -> Result<Candidate, Reject> {
    let first_block = function.blocks.get(first).ok_or(Reject::ControlShape)?;
    let Terminator::SwitchBool {
        discr: first_discr,
        false_target: first_false,
        true_target: first_true,
    } = &first_block.terminator
    else {
        return Err(Reject::ControlShape);
    };

    let shape = if let Some((second_false, second_true)) = bool_targets(function, *first_true) {
        if second_false == *first_false {
            Some((
                ShortCircuitKind::And,
                *first_true,
                second_true,
                *first_false,
            ))
        } else {
            None
        }
    } else {
        None
    }
    .or_else(|| {
        let (second_false, second_true) = bool_targets(function, *first_false)?;
        (second_true == *first_true).then_some((
            ShortCircuitKind::Or,
            *first_false,
            *first_true,
            second_false,
        ))
    })
    .ok_or(Reject::ControlShape)?;
    let (kind, second, update, join) = shape;

    let distinct = [first, second, update, join]
        .into_iter()
        .collect::<BTreeSet<_>>();
    if distinct.len() != 4
        || !matches!(
            function.blocks.get(update).map(|block| &block.terminator),
            Some(Terminator::Goto(target)) if *target == join
        )
    {
        return Err(Reject::ControlShape);
    }

    if !has_exact_predecessors(cfg, second, &[first]) {
        return Err(Reject::ControlShape);
    }
    let update_predecessors: &[BasicBlockId] = match kind {
        ShortCircuitKind::And => &[second],
        ShortCircuitKind::Or => &[first, second],
    };
    if !has_exact_predecessors(cfg, update, update_predecessors) {
        return Err(Reject::ControlShape);
    }

    let first_condition =
        match_fresh_comparison(function, first_block.statements.last(), first_discr, counts)?;
    let second_block = function.blocks.get(second).ok_or(Reject::ControlShape)?;
    let [second_comparison] = second_block.statements.as_slice() else {
        return Err(Reject::PredicateShape);
    };
    let Terminator::SwitchBool {
        discr: second_discr,
        ..
    } = &second_block.terminator
    else {
        return Err(Reject::ControlShape);
    };
    let second_condition =
        match_fresh_comparison(function, Some(second_comparison), second_discr, counts)?;
    if first_condition == second_condition {
        return Err(Reject::PredicateShape);
    }

    let update_block = function.blocks.get(update).ok_or(Reject::ControlShape)?;
    let reduction = match_reduction(function, update_block, counts)?;
    if is_promotable_i32_local(function, reduction.accumulator)
        && !address_taken.contains(&reduction.accumulator)
    {
        Ok(Candidate {
            kind,
            first,
            second,
            update,
            join,
            first_condition,
            second_condition,
            second_comparison: second_comparison.clone(),
            accumulator: reduction.accumulator,
            contribution: reduction.contribution,
        })
    } else {
        Err(Reject::AddressTaken)
    }
}

fn is_promotable_i32_local(function: &MirFunction, local: LocalId) -> bool {
    function.locals.get(local).is_some_and(|decl| {
        decl.ty == MirType::I32
            && decl.object.is_none()
            && matches!(
                decl.kind,
                LocalKind::Source | LocalKind::Temp | LocalKind::Param
            )
    })
}

fn address_taken_locals(function: &MirFunction) -> HashSet<LocalId> {
    // PERF: AliasFacts also solves pointer provenance to a fixed point. This
    // transform only needs the narrower "was this scalar's address exposed?"
    // fact, so a linear AddressOf scan avoids rebuilding the full alias model
    // on no-op loop-optimizer rounds.
    let mut addressed = HashSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                rvalue: Rvalue::AddressOf(place),
                ..
            } = statement
            {
                collect_addressed_locals(place, &mut addressed);
            }
        }
    }
    addressed
}

fn collect_addressed_locals(place: &Place, addressed: &mut HashSet<LocalId>) {
    match place {
        Place::Local(local) => {
            addressed.insert(*local);
        }
        Place::Index { base, .. } => collect_addressed_locals(base, addressed),
        Place::Global(_) | Place::Deref(_) => {}
    }
}

fn bool_targets(
    function: &MirFunction,
    block: BasicBlockId,
) -> Option<(BasicBlockId, BasicBlockId)> {
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &function.blocks.get(block)?.terminator
    else {
        return None;
    };
    Some((*false_target, *true_target))
}

fn has_exact_predecessors(
    cfg: &crate::mir::analysis::Cfg,
    block: BasicBlockId,
    expected: &[BasicBlockId],
) -> bool {
    let actual = cfg
        .predecessors(block)
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let expected = expected.iter().copied().collect::<BTreeSet<_>>();
    actual == expected
}

fn match_fresh_comparison(
    function: &MirFunction,
    statement: Option<&Statement>,
    discr: &Operand,
    counts: &LocalCounts,
) -> Result<LocalId, Reject> {
    let condition = copied_local(discr).ok_or(Reject::PredicateShape)?;
    let Some(Statement::Assign {
        place: Place::Local(destination),
        rvalue: Rvalue::Binary { op, lhs, rhs, ty },
    }) = statement
    else {
        return Err(Reject::PredicateShape);
    };
    if *destination != condition
        || *ty != ScalarType::I32
        || !is_comparison(*op)
        || !is_plain_i32_operand(function, lhs)
        || !is_plain_i32_operand(function, rhs)
        || !counts.is_single_def_single_use(condition)
        || !function.locals.get(condition).is_some_and(|decl| {
            decl.ty == MirType::I32 && decl.object.is_none() && decl.kind == LocalKind::Temp
        })
    {
        return Err(Reject::PredicateShape);
    }
    Ok(condition)
}

fn is_comparison(op: MirBinaryOp) -> bool {
    matches!(
        op,
        MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge
    )
}

fn is_plain_i32_operand(function: &MirFunction, operand: &Operand) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(_)) => true,
        Operand::Copy(place) => matches!(
            place.as_ref(),
            Place::Local(local)
                if function
                    .locals
                    .get(*local)
                    .is_some_and(|decl| decl.ty == MirType::I32 && decl.object.is_none())
        ),
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => false,
    }
}

fn match_reduction(
    function: &MirFunction,
    block: &BasicBlock,
    counts: &LocalCounts,
) -> Result<Reduction, Reject> {
    match block.statements.as_slice() {
        [
            Statement::Assign {
                place: Place::Local(accumulator),
                rvalue,
            },
        ] => reduction_from_add(function, *accumulator, rvalue),
        [
            Statement::Assign {
                place: Place::Local(temporary),
                rvalue,
            },
            Statement::Assign {
                place: Place::Local(accumulator),
                rvalue: Rvalue::Use(temporary_value),
            },
        ] if copied_local(temporary_value) == Some(*temporary)
            && counts.is_single_def_single_use(*temporary) =>
        {
            reduction_from_add(function, *accumulator, rvalue)
        }
        _ => Err(Reject::ReductionShape),
    }
}

fn reduction_from_add(
    function: &MirFunction,
    accumulator: LocalId,
    rvalue: &Rvalue,
) -> Result<Reduction, Reject> {
    let Rvalue::Binary {
        op: MirBinaryOp::Add,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return Err(Reject::ReductionShape);
    };
    let lhs_is_accumulator = copied_local(lhs) == Some(accumulator);
    let rhs_is_accumulator = copied_local(rhs) == Some(accumulator);
    if lhs_is_accumulator == rhs_is_accumulator {
        return Err(Reject::ReductionShape);
    }
    let contribution = if lhs_is_accumulator { rhs } else { lhs };
    if !is_plain_i32_operand(function, contribution) {
        return Err(Reject::ReductionShape);
    }
    Ok(Reduction {
        accumulator,
        contribution: contribution.clone(),
    })
}

fn copied_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

fn statement_local_def(statement: &Statement) -> Option<LocalId> {
    match statement {
        Statement::Assign {
            place: Place::Local(local),
            ..
        }
        | Statement::ZeroInit {
            place: Place::Local(local),
            ..
        } => Some(*local),
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => None,
    }
}

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
    let combined = push_i32_temp(function, ".branchless.predicate");
    let mask = push_i32_temp(function, ".branchless.mask");
    let selected = push_i32_temp(function, ".branchless.value");
    let Some(first) = function.blocks.get_mut(candidate.first) else {
        return Err(CompileError::new(
            "internal error: missing branchless-reduction head block",
        ));
    };

    // The second comparison is the only speculated operation. The matcher
    // proves it is an i32 local/constant comparison, so it has no side effect,
    // memory access, or trap. Both comparison results are exactly 0 or 1.
    first.statements.push(candidate.second_comparison);
    first.statements.push(Statement::Assign {
        place: Place::Local(combined),
        rvalue: binary_i32(
            candidate.kind.combine_op(),
            copy_local(candidate.first_condition),
            copy_local(candidate.second_condition),
        ),
    });
    first.statements.push(Statement::Assign {
        place: Place::Local(mask),
        rvalue: unary_i32(MirUnaryOp::Neg, copy_local(combined)),
    });
    first.statements.push(Statement::Assign {
        place: Place::Local(selected),
        rvalue: binary_i32(
            MirBinaryOp::BitAnd,
            candidate.contribution,
            copy_local(mask),
        ),
    });
    first.statements.push(Statement::Assign {
        place: Place::Local(candidate.accumulator),
        rvalue: binary_i32(
            MirBinaryOp::Add,
            copy_local(candidate.accumulator),
            copy_local(selected),
        ),
    });
    first.terminator = Terminator::Goto(candidate.join);

    // PERF: The conditional branch pair is replaced by a fixed mask chain.
    // On huffman-01/02/03, a 5x5 QEMU SysY-time on/off run reduced mean time
    // from 91.355 ms to 82.218 ms with no spill, reload, store, or frame growth;
    // the accepted code-size cost was 106 bytes across four rewritten loops.
    // Exact predecessor checks prove the old predicate and update blocks have
    // no remaining entry after redirecting `first`. Clear them now so later
    // loop analyses never observe duplicate definitions; SimplifyCfg removes
    // the unreachable arena entries after the remaining loop transforms.
    for dead_block in [candidate.second, candidate.update] {
        let Some(block) = function.blocks.get_mut(dead_block) else {
            return Err(CompileError::new(
                "internal error: missing branchless-reduction dead block",
            ));
        };
        block.statements.clear();
        block.terminator = Terminator::Unreachable;
    }
    Ok(())
}

fn push_i32_temp(function: &mut MirFunction, name: &str) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}
