use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::hir::symbol::{SymbolId, SymbolKind, SymbolTable};
use crate::mir::core::cfg::{block_index, predecessor_counts};
use crate::mir::core::expr::{const_i32, operand_const_i32, operand_local};
use crate::mir::core::visit::{
    statement_def_place, statement_reads_local, terminator_reads_local,
    visit_statement_operands_mut, visit_terminator_operands_mut,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType, Operand,
    Place, Rvalue, Statement, Terminator,
};

pub struct LoopOverwriteElim;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FunctionEffects {
    may_write_or_observe: bool,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    header: BasicBlockId,
    body: BasicBlockId,
    latch: BasicBlockId,
    exit: BasicBlockId,
    induction: LocalId,
    induction_update_index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NonZeroProof {
    PositiveOnTakenEdge,
    NeedsNonNegativeInduction,
}

#[derive(Debug, Clone, Copy)]
struct HeaderShape {
    induction: LocalId,
    body: BasicBlockId,
    exit: BasicBlockId,
    proof: NonZeroProof,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DefSite {
    Statement {
        block: BasicBlockId,
        statement: usize,
    },
    CallDestination {
        block: BasicBlockId,
    },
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
        let effects = function_effects(program, &symbols);
        let mut eliminated = 0usize;
        for function in &mut program.functions {
            eliminated += eliminate_function(function, &symbols, &effects)?;
        }
        if eliminated != 0 {
            ctx.stats
                .inc(self.info().name, "loops_rewritten", eliminated);
        }
        Ok(ChangeSet::cfg().preserved_if(eliminated != 0))
    }
}

fn eliminate_function(
    function: &mut MirFunction,
    symbols: &SymbolTable,
    effects: &BTreeMap<u32, FunctionEffects>,
) -> Result<usize, CompileError> {
    let pred_count = predecessor_counts(function)?;
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut changed = 0usize;

    for header in block_ids {
        let Some(candidate) = find_candidate(function, symbols, effects, &pred_count, header)
        else {
            continue;
        };
        apply_candidate(function, candidate)?;
        changed += 1;
    }

    Ok(changed)
}

fn find_candidate(
    function: &MirFunction,
    symbols: &SymbolTable,
    effects: &BTreeMap<u32, FunctionEffects>,
    pred_count: &[usize],
    header: BasicBlockId,
) -> Option<Candidate> {
    let header_block = function.blocks.get(header)?;
    let shape = header_shape(header_block)?;
    if shape.body == shape.exit || shape.body == header || shape.exit == header {
        return None;
    }
    if pred_count.get(block_index(function, shape.body).ok()?) != Some(&1) {
        return None;
    }

    let body_block = function.blocks.get(shape.body)?;
    let Terminator::Call {
        callee,
        args: _,
        destination,
        target: latch,
    } = &body_block.terminator
    else {
        return None;
    };
    if !call_is_readonly(*callee, effects) {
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

    if *latch == header || *latch == shape.body || *latch == shape.exit {
        return None;
    }
    if pred_count.get(block_index(function, *latch).ok()?) != Some(&1) {
        return None;
    }
    let latch_block = function.blocks.get(*latch)?;
    if !matches!(&latch_block.terminator, Terminator::Goto(target) if *target == header) {
        return None;
    }
    if !block_statements_are_local_and_side_effect_free(function, latch_block) {
        return None;
    }
    let update_index = induction_decrement_index(latch_block, shape.induction)?;
    if !loop_has_no_carried_local_state(body_block, latch_block, shape.induction, update_index) {
        return None;
    }
    if shape.proof == NonZeroProof::NeedsNonNegativeInduction
        && !induction_has_nonnegative_entry_def(
            function,
            symbols,
            shape.induction,
            *latch,
            update_index,
        )
    {
        return None;
    }

    Some(Candidate {
        header,
        body: shape.body,
        latch: *latch,
        exit: shape.exit,
        induction: shape.induction,
        induction_update_index: update_index,
    })
}

fn apply_candidate(function: &mut MirFunction, candidate: Candidate) -> Result<(), CompileError> {
    let Some(body) = function.blocks.get_mut(candidate.body) else {
        return Err(CompileError::new("internal error: invalid loop body"));
    };
    replace_local_uses_with_const_one(body, candidate.induction);

    let Some(latch) = function.blocks.get_mut(candidate.latch) else {
        return Err(CompileError::new("internal error: invalid loop latch"));
    };
    replace_local_uses_with_const_one(latch, candidate.induction);
    latch.statements[candidate.induction_update_index] = Statement::Assign {
        place: Place::Local(candidate.induction),
        rvalue: Rvalue::Use(const_i32(0)),
    };
    latch.terminator = Terminator::Goto(candidate.exit);

    let _ = candidate.header;
    Ok(())
}

fn header_shape(block: &BasicBlock) -> Option<HeaderShape> {
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    let rvalue = local_def_in_block(block, operand_local(discr)?)?;
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: crate::hir::ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    let (local, constant, op) = comparison_local_const(*op, lhs, rhs)?;
    match (op, constant) {
        (MirBinaryOp::Ne, 0) => Some(HeaderShape {
            induction: local,
            body: *true_target,
            exit: *false_target,
            proof: NonZeroProof::NeedsNonNegativeInduction,
        }),
        (MirBinaryOp::Eq, 0) => Some(HeaderShape {
            induction: local,
            body: *false_target,
            exit: *true_target,
            proof: NonZeroProof::NeedsNonNegativeInduction,
        }),
        (MirBinaryOp::Gt, 0) | (MirBinaryOp::Ge, 1) => Some(HeaderShape {
            induction: local,
            body: *true_target,
            exit: *false_target,
            proof: NonZeroProof::PositiveOnTakenEdge,
        }),
        (MirBinaryOp::Le, 0) | (MirBinaryOp::Lt, 1) => Some(HeaderShape {
            induction: local,
            body: *false_target,
            exit: *true_target,
            proof: NonZeroProof::PositiveOnTakenEdge,
        }),
        _ => None,
    }
}

fn comparison_local_const(
    op: MirBinaryOp,
    lhs: &Operand,
    rhs: &Operand,
) -> Option<(LocalId, i32, MirBinaryOp)> {
    if let (Some(local), Some(constant)) = (operand_local(lhs), operand_const_i32(rhs)) {
        return Some((local, constant, op));
    }
    if let (Some(constant), Some(local)) = (operand_const_i32(lhs), operand_local(rhs)) {
        return Some((local, constant, invert_comparison(op)));
    }
    None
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

fn local_def_in_block(block: &BasicBlock, local: LocalId) -> Option<&Rvalue> {
    block.statements.iter().rev().find_map(|statement| {
        let Statement::Assign {
            place: Place::Local(dst),
            rvalue,
        } = statement
        else {
            return None;
        };
        (*dst == local).then_some(rvalue)
    })
}

fn call_is_readonly(callee: SymbolId, effects: &BTreeMap<u32, FunctionEffects>) -> bool {
    effects
        .get(&callee.raw())
        .is_some_and(|effect| !effect.may_write_or_observe)
}

fn block_statements_are_local_and_side_effect_free(
    function: &MirFunction,
    block: &BasicBlock,
) -> bool {
    block
        .statements
        .iter()
        .all(|statement| statement_is_local_and_side_effect_free(function, statement))
}

fn statement_is_local_and_side_effect_free(function: &MirFunction, statement: &Statement) -> bool {
    match statement {
        Statement::Assign {
            place: Place::Local(local),
            ..
        } => local_is_plain_value(function, *local),
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => false,
    }
}

fn local_is_plain_value(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.object.is_none() && decl.ty != MirType::Void)
}

fn induction_decrement_index(block: &BasicBlock, induction: LocalId) -> Option<usize> {
    let (index, statement) = block.statements.iter().enumerate().next_back()?;
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue,
    } = statement
    else {
        return None;
    };
    if *dst != induction {
        return None;
    }
    if assignment_is_induction_minus_one(rvalue, induction, &block.statements[..index]) {
        Some(index)
    } else {
        None
    }
}

fn assignment_is_induction_minus_one(
    rvalue: &Rvalue,
    induction: LocalId,
    previous: &[Statement],
) -> bool {
    if rvalue_is_induction_minus_one(rvalue, induction) {
        return true;
    }
    let Rvalue::Use(operand) = rvalue else {
        return false;
    };
    let Some(local) = operand_local(operand) else {
        return false;
    };
    previous.iter().rev().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(dst),
                rvalue,
            } if *dst == local && rvalue_is_induction_minus_one(rvalue, induction)
        )
    })
}

fn rvalue_is_induction_minus_one(rvalue: &Rvalue, induction: LocalId) -> bool {
    matches!(
        rvalue,
        Rvalue::Binary {
            op: MirBinaryOp::Sub,
            lhs,
            rhs,
            ty: crate::hir::ScalarType::I32,
        } if operand_local(lhs) == Some(induction) && operand_const_i32(rhs) == Some(1)
    )
}

fn loop_has_no_carried_local_state(
    body: &BasicBlock,
    latch: &BasicBlock,
    induction: LocalId,
    induction_update_index: usize,
) -> bool {
    let loop_defs = loop_defined_locals(body, latch);
    let mut seen_defs = BTreeSet::new();

    if !scan_statement_uses_and_defs(
        body.statements.iter(),
        &body.terminator,
        &loop_defs,
        induction,
        &mut seen_defs,
    ) {
        return false;
    }
    for statement in &latch.statements[..=induction_update_index] {
        if !statement_local_uses_are_available(statement, &loop_defs, induction, &seen_defs) {
            return false;
        }
        if let Some(Place::Local(local)) = statement_def_place(statement) {
            seen_defs.insert(*local);
        }
    }
    !terminator_reads_any_loop_def(&latch.terminator, &loop_defs, induction, &seen_defs)
}

fn scan_statement_uses_and_defs<'a>(
    statements: impl Iterator<Item = &'a Statement>,
    terminator: &Terminator,
    loop_defs: &BTreeSet<LocalId>,
    induction: LocalId,
    seen_defs: &mut BTreeSet<LocalId>,
) -> bool {
    for statement in statements {
        if !statement_local_uses_are_available(statement, loop_defs, induction, seen_defs) {
            return false;
        }
        if let Some(Place::Local(local)) = statement_def_place(statement) {
            seen_defs.insert(*local);
        }
    }
    if !terminator_local_uses_are_available(terminator, loop_defs, induction, seen_defs) {
        return false;
    }
    if let Terminator::Call {
        destination: Some(Place::Local(local)),
        ..
    } = terminator
    {
        seen_defs.insert(*local);
    }
    true
}

fn statement_local_uses_are_available(
    statement: &Statement,
    loop_defs: &BTreeSet<LocalId>,
    induction: LocalId,
    seen_defs: &BTreeSet<LocalId>,
) -> bool {
    loop_defs
        .iter()
        .copied()
        .filter(|local| *local != induction && !seen_defs.contains(local))
        .all(|local| !statement_reads_local(statement, local))
}

fn terminator_local_uses_are_available(
    terminator: &Terminator,
    loop_defs: &BTreeSet<LocalId>,
    induction: LocalId,
    seen_defs: &BTreeSet<LocalId>,
) -> bool {
    loop_defs
        .iter()
        .copied()
        .filter(|local| *local != induction && !seen_defs.contains(local))
        .all(|local| !terminator_reads_local(terminator, local))
}

fn terminator_reads_any_loop_def(
    terminator: &Terminator,
    loop_defs: &BTreeSet<LocalId>,
    induction: LocalId,
    seen_defs: &BTreeSet<LocalId>,
) -> bool {
    !terminator_local_uses_are_available(terminator, loop_defs, induction, seen_defs)
}

fn loop_defined_locals(body: &BasicBlock, latch: &BasicBlock) -> BTreeSet<LocalId> {
    let mut defs = BTreeSet::new();
    for statement in body.statements.iter().chain(latch.statements.iter()) {
        if let Some(Place::Local(local)) = statement_def_place(statement) {
            defs.insert(*local);
        }
    }
    if let Terminator::Call {
        destination: Some(Place::Local(local)),
        ..
    } = &body.terminator
    {
        defs.insert(*local);
    }
    defs
}

fn induction_has_nonnegative_entry_def(
    function: &MirFunction,
    symbols: &SymbolTable,
    induction: LocalId,
    latch: BasicBlockId,
    induction_update_index: usize,
) -> bool {
    let nonnegative_call_dests = nonnegative_runtime_call_dests(function, symbols);
    let defs = local_defs(function, induction);
    let entry_defs = defs
        .into_iter()
        .filter(|def| {
            *def != DefSite::Statement {
                block: latch,
                statement: induction_update_index,
            }
        })
        .collect::<Vec<_>>();
    if entry_defs.len() != 1 {
        return false;
    }
    match entry_defs[0] {
        DefSite::Statement { block, statement } => {
            let Some(block) = function.blocks.get(block) else {
                return false;
            };
            let Some(Statement::Assign { rvalue, .. }) = block.statements.get(statement) else {
                return false;
            };
            rvalue_is_nonnegative_entry(rvalue, &nonnegative_call_dests)
        }
        DefSite::CallDestination { block } => {
            let Some(block) = function.blocks.get(block) else {
                return false;
            };
            matches!(
                &block.terminator,
                Terminator::Call { callee, .. } if runtime_call_returns_nonnegative(symbols, *callee)
            )
        }
    }
}

fn rvalue_is_nonnegative_entry(
    rvalue: &Rvalue,
    nonnegative_call_dests: &BTreeSet<LocalId>,
) -> bool {
    match rvalue {
        Rvalue::Use(Operand::Const(ConstValue::I32(value))) => *value >= 0,
        Rvalue::Use(operand) => {
            operand_local(operand).is_some_and(|local| nonnegative_call_dests.contains(&local))
        }
        _ => false,
    }
}

fn nonnegative_runtime_call_dests(
    function: &MirFunction,
    symbols: &SymbolTable,
) -> BTreeSet<LocalId> {
    let mut out = BTreeSet::new();
    for (_, block) in function.blocks.iter() {
        let Terminator::Call {
            callee,
            destination: Some(Place::Local(local)),
            ..
        } = &block.terminator
        else {
            continue;
        };
        if runtime_call_returns_nonnegative(symbols, *callee) {
            out.insert(*local);
        }
    }
    out
}

fn runtime_call_returns_nonnegative(symbols: &SymbolTable, callee: SymbolId) -> bool {
    symbols
        .get(callee)
        .is_some_and(|symbol| matches!(symbol.name.as_str(), "getarray" | "getfarray"))
}

fn local_defs(function: &MirFunction, local: LocalId) -> Vec<DefSite> {
    let mut defs = Vec::new();
    for (block_id, block) in function.blocks.iter() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            if matches!(statement_def_place(statement), Some(Place::Local(dst)) if *dst == local) {
                defs.push(DefSite::Statement {
                    block: block_id,
                    statement: statement_index,
                });
            }
        }
        if matches!(
            &block.terminator,
            Terminator::Call {
                destination: Some(Place::Local(dst)),
                ..
            } if *dst == local
        ) {
            defs.push(DefSite::CallDestination { block: block_id });
        }
    }
    defs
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

fn function_effects(program: &MirProgram, symbols: &SymbolTable) -> BTreeMap<u32, FunctionEffects> {
    let functions = program
        .functions
        .iter()
        .map(|function| function.symbol.raw())
        .collect::<BTreeSet<_>>();
    let mut effects = functions
        .iter()
        .copied()
        .map(|symbol| (symbol, FunctionEffects::default()))
        .collect::<BTreeMap<_, _>>();

    loop {
        let before = effects.clone();
        for function in &program.functions {
            let effect = infer_function_effect(function, symbols, &before, &functions);
            effects.insert(function.symbol.raw(), effect);
        }
        if effects == before {
            return effects;
        }
    }
}

fn infer_function_effect(
    function: &MirFunction,
    symbols: &SymbolTable,
    previous: &BTreeMap<u32, FunctionEffects>,
    functions: &BTreeSet<u32>,
) -> FunctionEffects {
    let mut effect = FunctionEffects::default();
    for (_, block) in function.blocks.iter() {
        if block.statements.iter().any(statement_may_write_or_observe)
            || terminator_may_write_or_observe(&block.terminator, symbols, previous, functions)
        {
            effect.may_write_or_observe = true;
            break;
        }
    }
    effect
}

fn statement_may_write_or_observe(statement: &Statement) -> bool {
    !matches!(
        statement,
        Statement::Assign {
            place: Place::Local(_),
            ..
        }
    )
}

fn terminator_may_write_or_observe(
    terminator: &Terminator,
    symbols: &SymbolTable,
    previous: &BTreeMap<u32, FunctionEffects>,
    functions: &BTreeSet<u32>,
) -> bool {
    let Terminator::Call { callee, .. } = terminator else {
        return false;
    };
    if functions.contains(&callee.raw()) {
        return previous
            .get(&callee.raw())
            .is_none_or(|effect| effect.may_write_or_observe);
    }
    symbols
        .get(*callee)
        .is_none_or(|symbol| symbol.kind != SymbolKind::Function)
}
