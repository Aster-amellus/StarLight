use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::NaturalLoop;
use crate::mir::analysis::loop_transition::LoopMemoryStreamTransition;
use crate::mir::core::expr::local_is_plain_i32;
use crate::mir::core::liveness::{LoopTransformBudget, peak_register_pressure};
use crate::mir::core::loop_facts::{LoopValueContract, loop_local_def_counts};
use crate::mir::core::loop_shape::{LoopConditionForm, LoopSimplifyForm};
use crate::mir::core::visit::{CopyLoadKind, LocalAccessCounts, map_statement_copy_loads};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, rejection_reasons};
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirFunction, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

/// Carries an exact previous-iteration store value into a distance-one load.
///
/// The supported loop is deliberately narrow: a pure counted-loop guard feeds
/// one straight-line body, one typed cursor advances by a nonzero constant
/// stride, and that body reads the preceding stream element before a
/// must-executing current-element store. Unknown aliasing or any additional
/// write that may touch the cursor's object rejects the transform.
pub struct LoopCarriedStoreForwarding;

impl MirPass for LoopCarriedStoreForwarding {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-carried-store-forwarding",
            "STARLIGHT_DISABLE_LOOP_CARRIED_STORE_FORWARDING",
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
            if !has_structural_candidate(function) {
                continue;
            }
            counters.inc("functions_analyzed");
            let analyses = ctx.snapshot_function(
                function,
                AnalysisUsage {
                    alias: true,
                    memory: true,
                    ..AnalysisUsage::scev_loops()
                },
            );
            let change = optimize_function(function, &analyses, &mut counters)?;
            total_change = total_change.union(change);
        }

        counters.record(self.info().name, ctx);
        Ok(total_change.preserved())
    }
}

rejection_reasons! {
    #[derive(Debug, Clone, Copy)]
    enum Reject {
        ControlShape => Capability, "rejected_control_shape",
        HeaderShape => Capability, "rejected_header_shape",
        MemoryShape => Capability, "rejected_memory_shape",
        Alias => Capability, "rejected_alias",
        Pressure => Profitability, "rejected_pressure",
    }
}

#[derive(Clone)]
struct LoopControl {
    preheader: BasicBlockId,
    header: BasicBlockId,
    body: BasicBlockId,
    exit: BasicBlockId,
    condition: LocalId,
    guard_statement: Statement,
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let local_counts = LocalAccessCounts::analyze(function);
    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        if natural_loop.unique_latch().is_none() {
            counters.reject(Reject::ControlShape);
            continue;
        }

        let Some(control) = discover_control(function, analyses, natural_loop, &local_counts)
        else {
            counters.reject(Reject::HeaderShape);
            continue;
        };
        let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
        let loop_def_counts = loop_local_def_counts(function, &loop_blocks)?;
        let Some(transition) =
            LoopMemoryStreamTransition::analyze_block(function, control.body, &loop_def_counts)
        else {
            counters.reject(Reject::MemoryShape);
            continue;
        };
        counters.inc("candidates_seen");

        if !transition.has_isolated_memory_state(analyses.alias(), analyses.memory(), natural_loop)
        {
            counters.reject(Reject::Alias);
            continue;
        }

        let existing_pressure = peak_register_pressure(function, analyses.cfg(), &loop_blocks);
        counters.add("candidate_integer_pressure", existing_pressure.integer);
        if !LoopTransformBudget::integer(1).admits(existing_pressure) {
            counters.reject(Reject::Pressure);
            continue;
        }

        rewrite_candidate(function, &control, &transition)?;
        counters.inc("rewrites");
        counters.inc("loads_removed_per_steady_iteration");
        // The CFG rotation and new loop-carried local invalidate every cached
        // structural, alias, memory-version, and scalar-evolution fact.
        return Ok(ChangeSet::cfg().union(ChangeSet::locals()));
    }

    Ok(ChangeSet::none())
}

fn discover_control(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    local_counts: &LocalAccessCounts,
) -> Option<LoopControl> {
    let form = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop)?;
    let values = LoopValueContract::analyze(function, analyses.cfg(), &form).ok()?;
    let counted = analyses.counted_loop(function, natural_loop)?;
    if !counted.has_single_latch_body(function, natural_loop, &form)
        || !counted.body_on_true
        || counted.comparison_statement != 0
        || counted.condition_form != LoopConditionForm::Direct
        || !counted.guard_suffix_is_exact
        || !local_is_plain_i32(function, counted.condition)
    {
        return None;
    }
    let header = function.blocks.get(counted.header)?;
    let [guard_statement] = header.statements.as_slice() else {
        return None;
    };

    // The first iteration bypasses the original header after the same guard is
    // evaluated in the preheader. Its sole definition therefore cannot feed
    // the body or escape; the original header remains the post-iteration test.
    if local_counts.definition_count(counted.condition) != 1
        || !values.is_rewrite_private(counted.condition)
    {
        return None;
    }

    Some(LoopControl {
        preheader: counted.preheader,
        header: counted.header,
        body: counted.latch,
        exit: counted.exit,
        condition: counted.condition,
        guard_statement: guard_statement.clone(),
    })
}

fn rewrite_candidate(
    function: &mut MirFunction,
    control: &LoopControl,
    transition: &LoopMemoryStreamTransition,
) -> Result<(), CompileError> {
    let carry = function.push_named_temp("loop.carry", MirType::from_scalar(transition.element));
    let seed_id = function.blocks.next_id();

    let body = function.blocks.get_mut(control.body).ok_or_else(|| {
        CompileError::new("internal error: loop-carried forwarding body disappeared")
    })?;
    if !matches!(body.terminator, Terminator::Goto(target) if target == control.header) {
        return Err(CompileError::new(
            "internal error: loop-carried forwarding latch changed before rewrite",
        ));
    }
    let load_statement = body
        .statements
        .get_mut(transition.read_statement)
        .ok_or_else(|| {
            CompileError::new("internal error: loop-carried forwarding load disappeared")
        })?;
    let mut replaced = 0;
    map_statement_copy_loads(load_statement, &mut |place, kind| {
        (kind == CopyLoadKind::OperandCopy && place == &transition.read_place).then(|| {
            replaced += 1;
            carry
        })
    });
    if replaced != 1 {
        return Err(CompileError::new(
            "internal error: loop-carried forwarding load shape changed",
        ));
    }
    if body
        .statements
        .get(transition.write_statement)
        .is_none_or(|statement| {
            !matches!(
                statement,
                Statement::Assign {
                    place,
                    rvalue: Rvalue::Use(value),
                } if place == &transition.write_place
                    && value == &transition.stored_value
            )
        })
    {
        return Err(CompileError::new(
            "internal error: loop-carried forwarding store changed before rewrite",
        ));
    }
    body.statements.insert(
        transition.write_statement + 1,
        Statement::Assign {
            place: Place::Local(carry),
            rvalue: Rvalue::Use(transition.stored_value.clone()),
        },
    );

    let preheader = function.blocks.get_mut(control.preheader).ok_or_else(|| {
        CompileError::new("internal error: loop-carried forwarding preheader disappeared")
    })?;
    if !matches!(preheader.terminator, Terminator::Goto(target) if target == control.header) {
        return Err(CompileError::new(
            "internal error: loop-carried forwarding preheader changed before rewrite",
        ));
    }
    preheader.statements.push(control.guard_statement.clone());
    preheader.terminator = Terminator::SwitchBool {
        discr: Operand::Copy(Box::new(Place::Local(control.condition))),
        false_target: control.exit,
        true_target: seed_id,
    };

    // PERF: One body-only seed load preserves zero-trip behavior. Directly
    // entering the first body avoids duplicating its already-proven pure guard;
    // the store value then supplies every later predecessor read, removing one
    // hot LSU operation per steady iteration. Exact cursor, alias, CFG, and
    // pressure gates above are the profitability and legality boundary.
    let inserted_seed = function.blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(carry),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(transition.read_place.clone()))),
        }],
        terminator: Terminator::Goto(control.body),
    });
    if inserted_seed != seed_id {
        return Err(CompileError::new(
            "internal error: loop-carried forwarding seed id changed",
        ));
    }

    Ok(())
}

fn has_structural_candidate(function: &MirFunction) -> bool {
    function
        .blocks
        .ids()
        .any(|block| LoopMemoryStreamTransition::block_has_stream_transition(function, block))
}
