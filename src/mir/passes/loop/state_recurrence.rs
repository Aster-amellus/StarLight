use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::alias::{MemoryClobber, MemoryKey};
use crate::mir::analysis::memory_ssa::MemoryAccessKind;
use crate::mir::analysis::range::IntRangeFact;
use crate::mir::analysis::scev::ScevGlobalModRec;
use crate::mir::core::expr::{assign_i32_binary, const_i32, copied_local, copy_local};
use crate::mir::core::loop_facts::{LoopValueContract, loop_local_def_counts};
use crate::mir::core::loop_shape::{CountedLoop, LoopConditionForm, LoopSimplifyForm};
use crate::mir::core::scalar_transfer::ScalarReplayPolicy;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, rejection_reasons};
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, MirBinaryOp, MirFunction, MirGlobal, MirProgram, MirType, Operand,
    Place, Rvalue, Statement, Terminator,
};

const MIN_REMAINING_ITERATIONS: i64 = 4;

/// Collapses an exact scalar-global modular recurrence after its first update.
///
/// Scalar SCEV supplies loop control and the recurrence equation. MemorySSA
/// separately proves that the direct-global key has exactly one read and one
/// write in the loop, with no other observable memory operation. Keeping the
/// first update preserves wrapping i32 addition for an arbitrary entry value;
/// the bounded remainder then makes the remaining affine summary safe.
pub struct LoopStateRecurrence;

impl MirPass for LoopStateRecurrence {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-state-recurrence",
            "STARLIGHT_DISABLE_LOOP_STATE_RECURRENCE",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let globals = program.globals.clone();
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                alias: true,
                range: true,
                memory: true,
                ..AnalysisUsage::scev_loops()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            optimize_function(function, &globals, analyses, counters)
        })
    }
}

rejection_reasons! {
    #[derive(Debug, Clone, Copy)]
    enum Reject {
        Control => Capability, "rejected_control",
        State => Capability, "rejected_state",
        Memory => Capability, "rejected_memory",
        Boundary => Capability, "rejected_boundary",
        Domain => Capability, "rejected_domain",
        Trips => Profitability, "rejected_trips",
    }
}

#[derive(Clone)]
struct Candidate {
    preheader: BasicBlockId,
    header: BasicBlockId,
    body: BasicBlockId,
    exit: BasicBlockId,
    guard: Statement,
    control: CountedLoop,
    recurrence: ScevGlobalModRec,
}

fn optimize_function(
    function: &mut MirFunction,
    globals: &[MirGlobal],
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    if !analyses.memory().is_complete() {
        counters.reject(Reject::Memory);
        return Ok(ChangeSet::none());
    }
    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        let Some(control) = analyses.counted_loop(function, natural_loop) else {
            counters.reject(Reject::Control);
            continue;
        };
        let Some(form) = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop) else {
            counters.reject(Reject::Boundary);
            continue;
        };
        if natural_loop.blocks.len() != 2
            || control.header == control.latch
            || control.body != control.latch
            || control.condition_form != LoopConditionForm::Direct
            || control.comparison != control.condition
            || !control.has_exact_forward_lt_guard()
            || !control.has_zero_start_unit_step()
            || form.preheader() != control.preheader
            || form.header() != control.header
            || form.unique_plain_goto_latch(function) != Some(control.latch)
            || form.dedicated_exits() != [control.exit]
        {
            counters.reject(Reject::Control);
            continue;
        }
        let Some(header) = function.blocks.get(control.header) else {
            counters.reject(Reject::Control);
            continue;
        };
        let [guard] = header.statements.as_slice() else {
            counters.reject(Reject::Control);
            continue;
        };

        for recurrence in analyses
            .scev()
            .loop_global_mod_recs(function, control.latch)
        {
            counters.inc("candidates_seen");
            let candidate = Candidate {
                preheader: control.preheader,
                header: control.header,
                body: control.body,
                exit: control.exit,
                guard: guard.clone(),
                control: control.clone(),
                recurrence,
            };
            match prove_candidate(function, globals, analyses, natural_loop, &form, &candidate) {
                Ok(()) => {
                    apply_candidate(function, &candidate)?;
                    counters.inc("collapsed_loops");
                    counters.inc("eliminated_backedges");
                    return Ok(ChangeSet::cfg().union(ChangeSet::memory()));
                }
                Err(reason) => counters.reject(reason),
            }
        }
    }
    Ok(ChangeSet::none())
}

fn prove_candidate(
    function: &MirFunction,
    globals: &[MirGlobal],
    analyses: &AnalysisSnapshot,
    natural_loop: &crate::mir::analysis::NaturalLoop,
    form: &LoopSimplifyForm,
    candidate: &Candidate,
) -> Result<(), Reject> {
    let recurrence = &candidate.recurrence;
    let loop_blocks = natural_loop.blocks.iter().copied().collect();
    let loop_def_counts =
        loop_local_def_counts(function, &loop_blocks).map_err(|_| Reject::Control)?;
    let bound_local = match &candidate.control.bound {
        Operand::Const(crate::hir::ConstValue::I32(_)) => None,
        bound => Some(copied_local(bound).ok_or(Reject::Control)?),
    };
    if recurrence.increment <= 0
        || recurrence.modulus <= 1
        || recurrence.increment >= recurrence.modulus
        || recurrence.result == candidate.control.induction
        || recurrence.result == candidate.control.condition
        || bound_local == Some(recurrence.result)
        || bound_local.is_some_and(|local| loop_def_counts.contains_key(&local))
        || !globals.iter().any(|global| {
            global.symbol == recurrence.symbol
                && global.object.is_none()
                && global.ty.scalar() == Some(ScalarType::I32)
        })
    {
        return Err(Reject::State);
    }
    let body = function.blocks.get(candidate.body).ok_or(Reject::Control)?;
    if body.statements[recurrence.write_statement + 1..]
        .iter()
        .any(|statement| !is_total_local_i32_assignment(function, statement))
    {
        return Err(Reject::State);
    }

    let key = MemoryKey::Global(recurrence.symbol.raw());
    let mut reads = 0usize;
    let mut writes = 0usize;
    for block in &natural_loop.blocks {
        for access in analyses
            .memory()
            .accesses_in_block(*block)
            .ok_or(Reject::Memory)?
        {
            match &access.kind {
                MemoryAccessKind::Use {
                    key: Some(used), ..
                } => match used {
                    // AliasFacts only creates Local keys for non-address-taken
                    // scalar values. Their observability is handled by the
                    // LoopValueContract below, not by the global state channel.
                    MemoryKey::Local(_) => {}
                    _ if used == &key => reads += 1,
                    _ => return Err(Reject::Memory),
                },
                MemoryAccessKind::Use { key: None, .. } => return Err(Reject::Memory),
                MemoryAccessKind::Def {
                    clobber:
                        MemoryClobber::Exact {
                            key: written,
                            clobbers_unknown,
                            ..
                        },
                } => match written {
                    MemoryKey::Local(_) => {}
                    _ if written == &key && !clobbers_unknown => writes += 1,
                    _ => return Err(Reject::Memory),
                },
                MemoryAccessKind::Def { .. } => return Err(Reject::Memory),
            }
        }
    }
    if reads != 1 || writes != 1 {
        return Err(Reject::Memory);
    }

    let contract =
        LoopValueContract::analyze(function, analyses.cfg(), form).map_err(|_| Reject::Boundary)?;
    if contract.has_address_exposed_defs() || !contract.outputs().is_empty() {
        return Err(Reject::Boundary);
    }

    let IntRangeFact::Range {
        max: upper_bound, ..
    } = analyses
        .range()
        .in_state(candidate.header)
        .map(|state| state.operand_fact(&candidate.control.bound))
        .unwrap_or(IntRangeFact::Unknown)
    else {
        return Err(Reject::Domain);
    };
    let max_remaining = i64::from(upper_bound) - 1;
    if max_remaining < MIN_REMAINING_ITERATIONS {
        return Err(Reject::Trips);
    }
    let max_delta = max_remaining
        .checked_mul(i64::from(recurrence.increment))
        .ok_or(Reject::Domain)?;
    let per_step_max = i64::from(recurrence.modulus - 1)
        .checked_add(i64::from(recurrence.increment))
        .ok_or(Reject::Domain)?;
    let aggregate_max = i64::from(recurrence.modulus - 1)
        .checked_add(max_delta)
        .ok_or(Reject::Domain)?;
    if max_remaining > i64::from(i32::MAX)
        || max_delta > i64::from(i32::MAX)
        || per_step_max > i64::from(i32::MAX)
        || aggregate_max > i64::from(i32::MAX)
    {
        return Err(Reject::Domain);
    }
    Ok(())
}

fn is_total_local_i32_assignment(function: &MirFunction, statement: &Statement) -> bool {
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
        .is_some_and(|decl| decl.ty == MirType::I32)
        && ScalarReplayPolicy::DirectCopy.accepts_rvalue(rvalue)
}

fn apply_candidate(function: &mut MirFunction, candidate: &Candidate) -> Result<(), CompileError> {
    let summary = function.blocks.next_id();
    let recurrence = &candidate.recurrence;
    let preheader_valid = function.blocks.get(candidate.preheader).is_some_and(
        |preheader| matches!(preheader.terminator, Terminator::Goto(target) if target == candidate.header),
    );
    let header_valid = function.blocks.get(candidate.header).is_some_and(|header| {
        matches!(
            header.terminator,
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } if false_target == candidate.exit && true_target == candidate.body
        )
    });
    if !preheader_valid || !header_valid {
        return Err(CompileError::new(
            "internal error: state-recurrence control changed before rewrite",
        ));
    }
    let state = Operand::Copy(Box::new(Place::Global(recurrence.symbol)));
    let statements = vec![
        assign_i32_binary(
            recurrence.result,
            MirBinaryOp::Sub,
            candidate.control.bound.clone(),
            copy_local(candidate.control.induction),
        ),
        assign_i32_binary(
            recurrence.result,
            MirBinaryOp::Mul,
            copy_local(recurrence.result),
            const_i32(recurrence.increment),
        ),
        assign_i32_binary(
            recurrence.result,
            MirBinaryOp::Add,
            state,
            copy_local(recurrence.result),
        ),
        assign_i32_binary(
            recurrence.result,
            MirBinaryOp::Rem,
            copy_local(recurrence.result),
            const_i32(recurrence.modulus),
        ),
        Statement::Assign {
            place: Place::Global(recurrence.symbol),
            rvalue: Rvalue::Use(copy_local(recurrence.result)),
        },
    ];

    let preheader = function
        .blocks
        .get_mut(candidate.preheader)
        .ok_or_else(|| {
            CompileError::new("internal error: state-recurrence preheader disappeared")
        })?;
    preheader.statements.push(candidate.guard.clone());
    preheader.terminator = Terminator::SwitchBool {
        discr: copy_local(candidate.control.condition),
        false_target: candidate.exit,
        true_target: candidate.body,
    };

    let header = function
        .blocks
        .get_mut(candidate.header)
        .ok_or_else(|| CompileError::new("internal error: state-recurrence header disappeared"))?;
    let Terminator::SwitchBool { true_target, .. } = &mut header.terminator else {
        return Err(CompileError::new(
            "internal error: validated state-recurrence header changed",
        ));
    };
    *true_target = summary;

    // PERF: The first iteration retains the original wrapping add/remainder.
    // Every later iteration is represented by this fixed five-statement
    // summary; conv2d's RNG loop removes up to 2046 global load/store/rem
    // iterations per generated element.
    let inserted = function
        .blocks
        .push(BasicBlock::goto(statements, candidate.exit));
    if inserted != summary {
        return Err(CompileError::new(
            "internal error: state-recurrence summary id changed",
        ));
    }
    Ok(())
}
