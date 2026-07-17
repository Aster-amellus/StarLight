use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::scev::ScevValue;
use crate::mir::core::expr::{const_i32, copy_local};
use crate::mir::core::loop_shape::unique_goto_preheader;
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
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    for loop_id in (0..analyses.loops().loops.len()).rev() {
        if !analyses.loop_nest().is_innermost(loop_id) {
            continue;
        }
        let Some(natural_loop) = analyses.loops().loops.get(loop_id) else {
            continue;
        };
        counters.inc("loops_seen");
        let Some(candidate) = match_candidate(function, analyses, natural_loop) else {
            counters.inc("rejected_legality_or_shape");
            continue;
        };
        apply_candidate(function, candidate)?;
        counters.inc("loops_unrolled");
        // The analysis snapshot describes the old CFG. One rewrite per
        // function lets the enclosing loop fixed point rebuild exact facts.
        return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
    }
    Ok(ChangeSet::none())
}

fn match_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
) -> Option<Candidate> {
    let _preheader = unique_goto_preheader(function, analyses.cfg(), natural_loop)?;
    if natural_loop.header == natural_loop.latch {
        return None;
    }
    let blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if blocks != HashSet::from([natural_loop.header, natural_loop.latch]) {
        return None;
    }

    let header = function.blocks.get(natural_loop.header)?;
    let [
        Statement::Assign {
            place: Place::Local(condition),
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs,
                    rhs: bound,
                    ty: ScalarType::I32,
                },
        },
    ] = header.statements.as_slice()
    else {
        return None;
    };
    let induction = copied_local(lhs)?;
    if !matches!(bound, Operand::Const(ConstValue::I32(_)) | Operand::Copy(_)) {
        return None;
    }
    let Terminator::SwitchBool {
        discr,
        false_target: exit,
        true_target: body,
    } = &header.terminator
    else {
        return None;
    };
    if copied_local(discr) != Some(*condition)
        || *body != natural_loop.latch
        || blocks.contains(exit)
    {
        return None;
    }

    let add_rec = analyses.scev().add_rec(natural_loop.header, induction)?;
    if add_rec.latch != natural_loop.latch
        || add_rec.step != 1
        || add_rec.start != ScevValue::ConstI32(0)
    {
        return None;
    }
    if operand_local(bound).is_some_and(|local| {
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

    let latch = function.blocks.get(natural_loop.latch)?;
    if !matches!(latch.terminator, Terminator::Goto(target) if target == natural_loop.header)
        || !(3..=MAX_BODY_STATEMENTS).contains(&latch.statements.len())
        || latch
            .statements
            .iter()
            .filter(|statement| statement_defines_local(statement, induction))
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
    if !body_has_memory_fed_scalar_recurrence(function, &latch.statements, induction) {
        return None;
    }

    Some(Candidate {
        header: natural_loop.header,
        latch: natural_loop.latch,
        exit: *exit,
        induction,
        condition: *condition,
        bound: bound.clone(),
        body: latch.statements.clone(),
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

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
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

fn copied_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(_) => None,
    }
}

fn push_i32_temp(function: &mut MirFunction, name: &str) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_owned()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}
