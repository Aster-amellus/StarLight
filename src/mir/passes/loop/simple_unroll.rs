use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::NaturalLoop;
use crate::mir::core::expr::{const_i32, copy_local, operand_local};
use crate::mir::core::loop_facts::LoopExitFacts;
use crate::mir::core::loop_shape::{LoopConditionForm, LoopSimplifyForm};
use crate::mir::core::visit::{statement_defines_local, visit_statement_use_locals};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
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
        let Some(mut candidate) = match_candidate(function, analyses, natural_loop) else {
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
            } else if !prepare_full_unroll_live_outs(
                function,
                analyses,
                natural_loop,
                &mut candidate,
                &mut exit_facts,
            ) {
                counters.inc("rejected_full_unroll_observable_state");
            } else {
                apply_full_unroll_candidate(function, candidate, trip_count)?;
                counters.inc("full_unrolls");
                counters.inc("loops_unrolled");
                // The analysis snapshot describes the old CFG. One rewrite per
                // function lets the enclosing loop fixed point rebuild exact facts.
                return Ok(ChangeSet::cfg());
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
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    candidate: &mut Candidate,
    exit_facts: &mut Option<LoopExitFacts>,
) -> bool {
    // An indirect write through either address would invalidate SCEV's exact
    // induction proof or make the removed per-iteration guard assignments
    // observable. Direct condition users are also rejected because the guard
    // would have supplied `true` before every original body execution.
    let Some(form) = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop) else {
        return false;
    };
    let Ok(contract) = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg())
        .contract(function, form.region(), form.header())
    else {
        return false;
    };
    if contract.is_address_exposed(candidate.induction)
        || contract.is_address_exposed(candidate.condition)
        || candidate.body.iter().any(|statement| {
            statement_defines_local(statement, candidate.condition)
                || statement_uses_local(statement, candidate.condition)
        })
    {
        return false;
    }
    candidate.condition_live_out = contract.is_output_at(candidate.condition, candidate.exit);
    true
}

fn match_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
) -> Option<Candidate> {
    let latch_id = natural_loop.unique_latch()?;
    if natural_loop.header == latch_id {
        return None;
    }
    let blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if blocks != HashSet::from([natural_loop.header, latch_id]) {
        return None;
    }

    let control = analyses.exact_forward_lt_loop(function, natural_loop)?;
    if control.condition_form != LoopConditionForm::Direct
        || control.body != latch_id
        || blocks.contains(&control.exit)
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

    let latch = function.blocks.get(latch_id)?;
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
    // increasing LSU traffic and spill pressure. Admit only the measured
    // profitable shape: a memory read feeds a scalar value carried between
    // iterations (for example an integer or floating-point reduction). Pure
    // store/copy loops retain the established no-unroll policy.
    if !body_has_memory_fed_scalar_recurrence(function, &latch.statements, control.induction) {
        return None;
    }

    Some(Candidate {
        header: natural_loop.header,
        latch: latch_id,
        exit: control.exit,
        induction: control.induction,
        condition: control.condition,
        bound: control.bound.clone(),
        body: latch.statements.clone(),
        condition_live_out: false,
    })
}

fn body_has_memory_fed_scalar_recurrence(
    function: &MirFunction,
    body: &[Statement],
    induction: LocalId,
) -> bool {
    if !body.iter().any(statement_reads_memory) {
        return false;
    }

    let assigned_scalars = body
        .iter()
        .filter_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(local),
                ..
            } if *local != induction
                && function
                    .locals
                    .get(*local)
                    .is_some_and(|declaration| declaration.ty.scalar().is_some()) =>
            {
                Some(*local)
            }
            Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => None,
        })
        .collect::<HashSet<_>>();
    if assigned_scalars.is_empty() {
        return false;
    }

    let mut defined = HashSet::new();
    for statement in body {
        let mut carries_value = false;
        visit_statement_use_locals(statement, &mut |local| {
            if assigned_scalars.contains(&local) && !defined.contains(&local) {
                carries_value = true;
            }
        });
        if carries_value {
            return true;
        }
        if let Statement::Assign {
            place: Place::Local(local),
            ..
        } = statement
        {
            defined.insert(*local);
        }
    }
    false
}

fn statement_reads_memory(statement: &Statement) -> bool {
    match statement {
        Statement::Assign { rvalue, .. } => rvalue_reads_memory(rvalue),
        Statement::Store { value, .. } => operand_reads_memory(value),
        Statement::ZeroInit { .. } => false,
    }
}

fn rvalue_reads_memory(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_reads_memory(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_reads_memory(arg),
        Rvalue::Binary { lhs, rhs, .. } => operand_reads_memory(lhs) || operand_reads_memory(rhs),
        Rvalue::Load(_) => true,
        Rvalue::AddressOf(_) => false,
    }
}

fn operand_reads_memory(operand: &Operand) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place)
            if !matches!(place.as_ref(), Place::Local(_))
    )
}

fn apply_full_unroll_candidate(
    function: &mut MirFunction,
    candidate: Candidate,
    trip_count: usize,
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
    let pair_limit = push_i32_temp(function, ".unroll.pair_limit");

    let tail_body = function.blocks.push(BasicBlock {
        statements: candidate.body.clone(),
        terminator: Terminator::Goto(candidate.exit),
    });
    let tail_header = function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(candidate.condition),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: copy_local(candidate.induction),
                rhs: candidate.bound.clone(),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.condition),
            false_target: candidate.exit,
            true_target: tail_body,
        },
    });
    let pair_header = function.blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pair_limit),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Sub,
                    lhs: candidate.bound.clone(),
                    rhs: const_i32(1),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(candidate.condition),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: copy_local(candidate.induction),
                    rhs: copy_local(pair_limit),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(candidate.condition),
            // The original entry guard proves the first iteration exists. If
            // a pair does not exist here, exactly one scalar iteration does.
            false_target: tail_body,
            true_target: candidate.latch,
        },
    });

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
    latch.statements.push(Statement::Assign {
        place: Place::Local(candidate.condition),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Lt,
            lhs: copy_local(candidate.induction),
            rhs: copy_local(pair_limit),
            ty: ScalarType::I32,
        },
    });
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

fn push_i32_temp(function: &mut MirFunction, name: &str) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_owned()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}
