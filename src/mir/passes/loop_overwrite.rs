use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::hir::symbol::SymbolTable;
use crate::mir::analysis::{FunctionEffectAnalysis, NaturalLoop};
use crate::mir::core::expr::{
    assign_i32_const, binary_operation_is_total, const_i32, operand_const_i32, operand_local,
    place_address_evaluation_is_discardable,
};
use crate::mir::core::loop_facts::LoopExitFacts;
use crate::mir::core::loop_shape::LoopSimplifyForm;
use crate::mir::core::visit::{
    LocalAccessCounts, LocalDefinitionSite, rvalue_reads_memory, visit_statement_operands_mut,
    visit_terminator_operands_mut,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType, Operand,
    Place, Rvalue, Statement, Terminator,
};

pub struct LoopOverwriteElim;

#[derive(Debug, Clone, Copy)]
struct Candidate {
    body: BasicBlockId,
    latch: BasicBlockId,
    exit: BasicBlockId,
    induction: LocalId,
    induction_update_index: usize,
}

impl MirPass for LoopOverwriteElim {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-overwrite-elimination",
            "STARLIGHT_DISABLE_LOOP_OVERWRITE",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let symbols = program.symbols.clone();
        let effects = FunctionEffectAnalysis::new(program);
        FunctionPassDriver::new(self.info(), AnalysisUsage::scev_loops()).run(
            program,
            ctx,
            |function, analyses, counters| {
                let eliminated = eliminate_function(function, &symbols, &effects, analyses)?;
                counters.add("loops_rewritten", eliminated);
                Ok(if eliminated != 0 {
                    ChangeSet::cfg()
                } else {
                    ChangeSet::none()
                })
            },
        )
    }
}

fn eliminate_function(
    function: &mut MirFunction,
    symbols: &SymbolTable,
    effects: &FunctionEffectAnalysis,
    analyses: &AnalysisSnapshot,
) -> Result<usize, CompileError> {
    let local_counts = LocalAccessCounts::analyze(function);
    let mut exit_facts = None;
    let candidates = analyses
        .loops()
        .loops
        .iter()
        .filter_map(|natural_loop| {
            find_candidate(
                function,
                symbols,
                effects,
                analyses,
                natural_loop,
                &local_counts,
                &mut exit_facts,
            )
        })
        .collect::<Vec<_>>();
    for candidate in &candidates {
        apply_candidate(function, candidate)?;
    }
    Ok(candidates.len())
}

fn find_candidate(
    function: &MirFunction,
    symbols: &SymbolTable,
    effects: &FunctionEffectAnalysis,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    local_counts: &LocalAccessCounts,
    exit_facts: &mut Option<LoopExitFacts>,
) -> Option<Candidate> {
    let form = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop)?;
    let counted = analyses.counted_loop(function, natural_loop)?;
    let needs_nonnegative_entry = match (
        counted.predicate,
        operand_const_i32(&counted.bound)?,
        counted.step,
    ) {
        (MirBinaryOp::Ne, 0, -1) => true,
        (MirBinaryOp::Gt, 0, -1) | (MirBinaryOp::Ge, 1, -1) => false,
        _ => return None,
    };
    if !counted.guard_suffix_is_exact
        || natural_loop.blocks.len() != 3
        || ![counted.header, counted.body, counted.latch]
            .iter()
            .all(|block| natural_loop.blocks.contains(block))
        || analyses.cfg().predecessors(counted.body) != [counted.header]
        || analyses.cfg().predecessors(counted.latch) != [counted.body]
    {
        return None;
    }
    let header_block = function.blocks.get(counted.header)?;
    // Invariant: the rewrite executes the header only at loop entry and
    // bypasses every later guard, including the final false evaluation. Every
    // skipped header statement must therefore be total and effect-free.
    if !block_statements_are_local_and_side_effect_free(function, header_block) {
        return None;
    }
    let body_block = function.blocks.get(counted.body)?;
    let Terminator::Call {
        callee,
        args,
        destination,
        target,
    } = &body_block.terminator
    else {
        return None;
    };
    if !effects.is_readonly(*callee) || !effects.is_total(*callee) {
        return None;
    }
    if !args.iter().all(argument_is_total_and_non_memory) {
        return None;
    }
    if !destination.as_ref().is_some_and(
        |place| matches!(place, Place::Local(local) if local_is_plain_value(function, *local)),
    ) {
        return None;
    }
    if !block_statements_are_local_and_side_effect_free(function, body_block) {
        return None;
    }

    if *target != counted.latch {
        return None;
    }
    let latch_block = function.blocks.get(counted.latch)?;
    if !matches!(&latch_block.terminator, Terminator::Goto(target) if *target == counted.header) {
        return None;
    }
    if !block_statements_are_local_and_side_effect_free(function, latch_block) {
        return None;
    }
    let update_index = *counted.induction_update_statements.last()?;
    if !matches!(
        latch_block.statements.get(update_index),
        Some(Statement::Assign {
            place: Place::Local(local),
            ..
        }) if *local == counted.induction
    ) {
        return None;
    }
    let exit_facts = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg());
    let values = exit_facts
        .contract(function, form.region(), form.header())
        .ok()?;
    // A header-defined value observed at the loop exit belongs to the final
    // false guard evaluation. The one-iteration rewrite does not reproduce
    // that evaluation, so retaining the entry value would be incorrect.
    if header_block.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                ..
            } if values.is_observable_at(*local, counted.exit)
        )
    }) {
        return None;
    }
    if values
        .defined()
        .iter()
        .any(|local| *local != counted.induction && exit_facts.is_live_at(counted.body, *local))
        || values.has_address_exposed_defs()
    {
        return None;
    }
    if needs_nonnegative_entry
        && !induction_has_nonnegative_entry_def(
            function,
            symbols,
            counted.induction,
            counted.latch,
            update_index,
            local_counts,
        )
    {
        return None;
    }

    Some(Candidate {
        body: counted.body,
        latch: counted.latch,
        exit: counted.exit,
        induction: counted.induction,
        induction_update_index: update_index,
    })
}

fn apply_candidate(function: &mut MirFunction, candidate: &Candidate) -> Result<(), CompileError> {
    let Some(body) = function.blocks.get_mut(candidate.body) else {
        return Err(CompileError::new("internal error: invalid loop body"));
    };
    replace_local_uses_with_const_one(body, candidate.induction);

    let Some(latch) = function.blocks.get_mut(candidate.latch) else {
        return Err(CompileError::new("internal error: invalid loop latch"));
    };
    replace_local_uses_with_const_one(latch, candidate.induction);
    latch.statements[candidate.induction_update_index] = assign_i32_const(candidate.induction, 0);
    latch.terminator = Terminator::Goto(candidate.exit);

    Ok(())
}

fn block_statements_are_local_and_side_effect_free(
    function: &MirFunction,
    block: &BasicBlock,
) -> bool {
    block.statements.iter().all(|statement| match statement {
        Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } => local_is_plain_value(function, *local) && rvalue_is_total_and_non_memory(rvalue),
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => false,
    })
}

fn argument_is_total_and_non_memory(argument: &Operand) -> bool {
    match argument {
        Operand::Const(_) => true,
        Operand::Copy(place) => matches!(place.as_ref(), Place::Local(_)),
        // The rewrite deliberately skips all but the final iteration. Even a
        // plain-local Move has an observable consumption count, so value
        // totality alone cannot admit it as skipped work.
        Operand::Move(_) => false,
    }
}

fn rvalue_is_total_and_non_memory(rvalue: &Rvalue) -> bool {
    if rvalue_reads_memory(rvalue) {
        return false;
    }
    match rvalue {
        Rvalue::Use(operand)
        | Rvalue::Unary { arg: operand, .. }
        | Rvalue::Cast { arg: operand, .. } => argument_is_total_and_non_memory(operand),
        Rvalue::Binary {
            op, lhs, rhs, ty, ..
        } => {
            argument_is_total_and_non_memory(lhs)
                && argument_is_total_and_non_memory(rhs)
                && binary_operation_is_total(*op, *ty, rhs)
        }
        Rvalue::AddressOf(place) => place_address_evaluation_is_discardable(place),
        Rvalue::Load(_) => false,
    }
}

fn local_is_plain_value(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.object.is_none() && decl.ty != MirType::Void)
}

fn induction_has_nonnegative_entry_def(
    function: &MirFunction,
    symbols: &SymbolTable,
    induction: LocalId,
    latch: BasicBlockId,
    induction_update_index: usize,
    local_counts: &LocalAccessCounts,
) -> bool {
    let Some(entry_def) = local_counts.unique_definition_where(induction, |def| {
        def != LocalDefinitionSite::Statement {
            block: latch,
            index: induction_update_index,
        }
    }) else {
        return false;
    };
    match entry_def {
        LocalDefinitionSite::Statement { block, index } => {
            let Some(block) = function.blocks.get(block) else {
                return false;
            };
            let Some(Statement::Assign { rvalue, .. }) = block.statements.get(index) else {
                return false;
            };
            match rvalue {
                Rvalue::Use(Operand::Const(ConstValue::I32(value))) => *value >= 0,
                Rvalue::Use(operand) => operand_local(operand).is_some_and(|local| {
                    function.blocks.iter().any(|(_, block)| {
                        matches!(
                            &block.terminator,
                            Terminator::Call {
                                callee,
                                destination: Some(Place::Local(destination)),
                                ..
                            } if *destination == local
                                && symbols.function_contract(*callee).returns_nonnegative
                        )
                    })
                }),
                _ => false,
            }
        }
        LocalDefinitionSite::Call { block } => function.blocks.get(block).is_some_and(|block| {
            matches!(
                &block.terminator,
                Terminator::Call { callee, .. }
                    if symbols.function_contract(*callee).returns_nonnegative
            )
        }),
    }
}

fn replace_local_uses_with_const_one(block: &mut BasicBlock, local: LocalId) {
    for statement in &mut block.statements {
        visit_statement_operands_mut(statement, &mut |operand| {
            replace_operand_local_with_one(operand, local);
        });
    }
    visit_terminator_operands_mut(&mut block.terminator, &mut |operand| {
        replace_operand_local_with_one(operand, local);
    });
}

fn replace_operand_local_with_one(operand: &mut Operand, local: LocalId) {
    if operand_local(operand) == Some(local) {
        *operand = const_i32(1);
    }
}
