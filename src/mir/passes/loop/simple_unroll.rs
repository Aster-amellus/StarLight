use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::mir::analysis::NaturalLoop;
use crate::mir::core::expr::{assign_i32_binary, const_i32, copy_local, operand_local};
use crate::mir::core::loop_facts::{LoopEliminationContract, LoopExitFacts, LoopValueContract};
use crate::mir::core::loop_shape::{LoopConditionForm, LoopSimplifyForm};
use crate::mir::core::visit::{
    statement_defines_local, statement_reads_memory, visit_statement_use_locals,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType, Operand,
    Place, Rvalue, Statement, Terminator,
};

/// Unrolls a canonical single-block counted loop by two and keeps an exact
/// scalar tail for zero, odd, and runtime trip counts.
pub struct SimpleLoopUnroll;

const MAX_BODY_STATEMENTS: usize = 14;
const MAX_FULL_UNROLL_TRIP_COUNT: usize = 5;
// PERF: The admitted conv interior is 10 statements x 5 iterations. Capping
// the cloned body at 50 admits that measured hot loop while bounding I-cache
// growth for every other exact-trip candidate.
const MAX_FULL_UNROLL_CLONED_STATEMENTS: usize = 50;

impl MirPass for SimpleLoopUnroll {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("simple-loop-unroll", "STARLIGHT_DISABLE_SIMPLE_LOOP_UNROLL")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                cfg: true,
                loops: true,
                loop_nest: true,
                scev: true,
                ..AnalysisUsage::none()
            },
        )
        .run(program, ctx, optimize_function)
    }
}

#[derive(Clone)]
struct Candidate {
    header: BasicBlockId,
    latch: BasicBlockId,
    exit: BasicBlockId,
    induction: LocalId,
    condition: LocalId,
    bound: Operand,
    body: Vec<Statement>,
    condition_live_out: bool,
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut exit_facts = None;
    for loop_id in (0..analyses.loops().loops.len()).rev() {
        if !analyses.loop_nest().is_innermost(loop_id) {
            continue;
        }
        let Some(natural_loop) = analyses.loops().loops.get(loop_id) else {
            continue;
        };
        counters.inc("loops_seen");
        let Some((mut candidate, values)) =
            match_candidate(function, analyses, natural_loop, &mut exit_facts)
        else {
            counters.inc("rejected_legality_or_shape");
            continue;
        };
        if let Some(trip_count) = exact_constant_trip_count(&candidate) {
            if trip_count > MAX_FULL_UNROLL_TRIP_COUNT {
                counters.inc("rejected_full_unroll_trip_count");
            } else if candidate
                .body
                .len()
                .checked_mul(trip_count)
                .is_none_or(|statements| statements > MAX_FULL_UNROLL_CLONED_STATEMENTS)
            {
                counters.inc("rejected_full_unroll_statement_budget");
            } else if let Some(boundary) =
                prepare_full_unroll_live_outs(&mut candidate, trip_count, &values)
            {
                apply_full_unroll_candidate(function, candidate, trip_count, boundary)?;
                counters.inc("full_unrolls");
                counters.inc("loops_unrolled");
                // The analysis snapshot describes the old CFG. One rewrite per
                // function lets the enclosing loop fixed point rebuild exact facts.
                return Ok(ChangeSet::cfg());
            } else {
                counters.inc("rejected_full_unroll_observable_state");
            }
        }

        apply_factor_two_candidate(function, candidate)?;
        counters.inc("factor_two_unrolls");
        counters.inc("loops_unrolled");
        // The analysis snapshot describes the old CFG. One rewrite per
        // function lets the enclosing loop fixed point rebuild exact facts.
        return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
    }
    Ok(ChangeSet::none())
}

fn exact_constant_trip_count(candidate: &Candidate) -> Option<usize> {
    let Operand::Const(ConstValue::I32(bound)) = &candidate.bound else {
        return None;
    };
    // `match_candidate` already proved the SCEV recurrence `{0,+,1}` and the
    // canonical `i < bound` header. A non-negative constant bound is therefore
    // the exact trip count, not an estimate.
    usize::try_from(*bound).ok()
}

fn prepare_full_unroll_live_outs(
    candidate: &mut Candidate,
    trip_count: usize,
    values: &LoopValueContract,
) -> Option<LoopEliminationContract> {
    // An indirect write through either address would invalidate SCEV's exact
    // induction proof or make the removed per-iteration guard assignments
    // observable. Direct condition users are also rejected because the guard
    // would have supplied `true` before every original body execution.
    if values.is_address_exposed(candidate.induction)
        || values.is_address_exposed(candidate.condition)
        || candidate.body.iter().any(|statement| {
            statement_defines_local(statement, candidate.condition)
                || statement_uses_local(statement, candidate.condition)
        })
    {
        return None;
    }
    // This is the MIR-level LCSSA output mapping for loop elimination.
    // The zero-trip replacement preserves every entry value. Otherwise each
    // loop output must either be the explicitly repaired guard or be produced
    // by every expanded body iteration; an unmapped output makes deleting the
    // loop boundary invalid even when the local is not address-exposed.
    let boundary = values
        .elimination_contract(|local| {
            trip_count == 0
                || local == candidate.condition
                || candidate
                    .body
                    .iter()
                    .any(|statement| statement_defines_local(statement, local))
        })
        .ok()?;
    candidate.condition_live_out = values.is_output_at(candidate.condition, candidate.exit);
    Some(boundary)
}

fn match_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    exit_facts: &mut Option<LoopExitFacts>,
) -> Option<(Candidate, LoopValueContract)> {
    let form = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop)?;
    let control = analyses.exact_forward_lt_loop(function, natural_loop)?;
    if control.condition_form != LoopConditionForm::Direct
        || !control.has_single_latch_body(function, natural_loop, &form)
        || !control.has_zero_start_unit_step()
    {
        return None;
    }
    if operand_local(&control.bound).is_some_and(|local| {
        natural_loop.blocks.iter().any(|block_id| {
            function.blocks.get(*block_id).is_some_and(|block| {
                block
                    .statements
                    .iter()
                    .any(|statement| statement_defines_local(statement, local))
            })
        })
    }) {
        return None;
    }

    let values = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg())
        .contract(function, form.region(), form.header())
        .ok()?;
    let latch = function.blocks.get(control.latch)?;
    if !matches!(latch.terminator, Terminator::Goto(target) if target == natural_loop.header)
        || !(3..=MAX_BODY_STATEMENTS).contains(&latch.statements.len())
        || latch
            .statements
            .iter()
            .filter(|statement| statement_defines_local(statement, control.induction))
            .count()
            != 1
    {
        return None;
    }
    // PERF: Generic memory-loop unrolling previously regressed BOOM by
    // increasing LSU traffic and spill pressure. Admit only a loop that both
    // reads memory and has a non-control scalar carried across the normalized
    // boundary (for example an integer or floating-point reduction). Pure
    // store/copy loops retain the established no-unroll policy.
    if !has_memory_loop_carried_scalar(function, &latch.statements, &values, control.induction) {
        return None;
    }

    let candidate = Candidate {
        header: natural_loop.header,
        latch: control.latch,
        exit: control.exit,
        induction: control.induction,
        condition: control.condition,
        bound: control.bound.clone(),
        body: latch.statements.clone(),
        condition_live_out: false,
    };
    Some((candidate, values))
}

fn has_memory_loop_carried_scalar(
    function: &MirFunction,
    body: &[Statement],
    values: &LoopValueContract,
    induction: LocalId,
) -> bool {
    body.iter().any(statement_reads_memory)
        && values.carried().iter().copied().any(|local| {
            local != induction
                && function
                    .locals
                    .get(local)
                    .is_some_and(|declaration| declaration.ty.scalar().is_some())
                && body
                    .iter()
                    .any(|statement| statement_defines_local(statement, local))
        })
}

fn apply_full_unroll_candidate(
    function: &mut MirFunction,
    candidate: Candidate,
    trip_count: usize,
    _boundary: LoopEliminationContract,
) -> Result<(), CompileError> {
    let cloned_statements = candidate
        .body
        .len()
        .checked_mul(trip_count)
        .ok_or_else(|| CompileError::new("full-unroll statement count overflow"))?;
    let mut expanded = Vec::with_capacity(cloned_statements.saturating_add(1));
    for _ in 0..trip_count {
        // PERF: The measured conv kc=5 loop retained two pair-loop guards and
        // one scalar-tail guard. Reusing the same locals keeps sequential lanes
        // from becoming simultaneously live while deleting that hot control.
        // Statement order is unchanged within and between iterations, so all
        // loads and stores retain their original program order.
        expanded.extend(candidate.body.iter().cloned());
    }
    if candidate.condition_live_out {
        // The original loop reaches its exit only after the final header
        // compare writes false. The loop-value contract makes this repair
        // conditional on an actual loop output instead of pass-local scanning.
        expanded.push(Statement::Assign {
            place: Place::Local(candidate.condition),
            rvalue: Rvalue::Use(const_i32(0)),
        });
    }

    let header = function
        .blocks
        .get_mut(candidate.header)
        .ok_or_else(|| CompileError::new("internal error: missing full-unroll header"))?;
    header.statements = expanded;
    header.terminator = Terminator::Goto(candidate.exit);

    let latch = function
        .blocks
        .get_mut(candidate.latch)
        .ok_or_else(|| CompileError::new("internal error: missing full-unroll body"))?;
    // No predecessor reaches the old latch after the header becomes straight
    // line. Removing its backedge immediately keeps subsequent loop analyses
    // from mistaking unreachable scaffolding for a residual counted loop.
    latch.statements.clear();
    latch.terminator = Terminator::Goto(candidate.exit);
    Ok(())
}

fn apply_factor_two_candidate(
    function: &mut MirFunction,
    candidate: Candidate,
) -> Result<(), CompileError> {
    let pair_limit = function.push_named_temp(".unroll.pair_limit", MirType::I32);

    let tail_body = function
        .blocks
        .push(BasicBlock::goto(candidate.body.clone(), candidate.exit));
    let tail_header = function.blocks.push(BasicBlock::switch_bool(
        vec![assign_i32_binary(
            candidate.condition,
            MirBinaryOp::Lt,
            copy_local(candidate.induction),
            candidate.bound.clone(),
        )],
        copy_local(candidate.condition),
        candidate.exit,
        tail_body,
    ));
    let pair_header = function.blocks.push(BasicBlock::switch_bool(
        vec![
            assign_i32_binary(
                pair_limit,
                MirBinaryOp::Sub,
                candidate.bound.clone(),
                const_i32(1),
            ),
            assign_i32_binary(
                candidate.condition,
                MirBinaryOp::Lt,
                copy_local(candidate.induction),
                copy_local(pair_limit),
            ),
        ],
        copy_local(candidate.condition),
        // The original entry guard proves the first iteration exists. If
        // a pair does not exist here, exactly one scalar iteration does.
        tail_body,
        candidate.latch,
    ));

    let header = function
        .blocks
        .get_mut(candidate.header)
        .ok_or_else(|| CompileError::new("internal error: missing unroll entry header"))?;
    header.terminator = Terminator::SwitchBool {
        discr: copy_local(candidate.condition),
        false_target: candidate.exit,
        true_target: pair_header,
    };

    let latch = function
        .blocks
        .get_mut(candidate.latch)
        .ok_or_else(|| CompileError::new("internal error: missing unroll body"))?;
    // PERF: Reusing the same MIR locals keeps factor-two growth from extending
    // parallel live ranges. The two copies remain sequential, exposing both
    // iterations to Machine scheduling without increasing semantic pressure.
    latch.statements.extend(candidate.body);
    latch.statements.push(assign_i32_binary(
        candidate.condition,
        MirBinaryOp::Lt,
        copy_local(candidate.induction),
        copy_local(pair_limit),
    ));
    latch.terminator = Terminator::SwitchBool {
        discr: copy_local(candidate.condition),
        false_target: tail_header,
        true_target: candidate.latch,
    };

    // `i` starts at zero, so the original entry guard proves `bound > 0` before
    // `bound - 1` executes. The subtraction therefore cannot overflow. Testing
    // `i < pair_limit` proves two complete iterations remain without forming
    // `i + 1`, which could overflow at INT_MAX after the final pair.
    Ok(())
}

fn statement_uses_local(statement: &Statement, local: LocalId) -> bool {
    let mut used = false;
    visit_statement_use_locals(statement, &mut |used_local| {
        used |= used_local == local;
    });
    used
}
