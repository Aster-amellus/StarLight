use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::Cfg;
use crate::mir::core::visit::{visit_operand_locals, visit_rvalue_locals};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlockId, LocalId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct DeferZeroInit;

impl MirPass for DeferZeroInit {
    fn info(&self) -> PassInfo {
        PassInfo::new("defer-zero-initialization")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut changed_functions = 0usize;
        for function in &mut program.functions {
            if defer_function_zero_init(function)? {
                changed_functions += 1;
            }
        }
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        Ok(ChangeSet::memory().preserved_if(changed_functions != 0))
    }
}

fn defer_function_zero_init(function: &mut MirFunction) -> Result<bool, CompileError> {
    let entry = function.entry;
    let Some(entry_block) = function.blocks.get(entry) else {
        return Ok(false);
    };
    let zero_prefix_len = entry_block
        .statements
        .iter()
        .take_while(|statement| matches!(statement, Statement::ZeroInit { .. }))
        .count();
    if zero_prefix_len == 0 || zero_prefix_len == entry_block.statements.len() {
        return Ok(false);
    }

    let zero_locals = entry_block.statements[..zero_prefix_len]
        .iter()
        .filter_map(zero_init_local)
        .collect::<HashSet<_>>();
    if zero_locals.len() != zero_prefix_len {
        return Ok(false);
    }

    let Some(target) = first_post_guard_block(function, entry, zero_prefix_len, &zero_locals)?
    else {
        return Ok(false);
    };
    if target == entry {
        return Ok(false);
    }
    // Invariant: moving an entry initialization into an existing block must
    // not increase its dynamic execution count. In particular, a loop header
    // may be the first block that observes the object, but inserting there
    // would clear it again on every backedge.
    if block_can_reenter(function, target) {
        return Ok(false);
    }

    let zero_inits = {
        let Some(entry_block) = function.blocks.get_mut(entry) else {
            return Ok(false);
        };
        entry_block
            .statements
            .drain(..zero_prefix_len)
            .collect::<Vec<_>>()
    };
    let Some(target_block) = function.blocks.get_mut(target) else {
        return Err(CompileError::new(
            "internal error: missing deferred zero-init target block",
        ));
    };
    target_block.statements.splice(0..0, zero_inits);
    Ok(true)
}

fn block_can_reenter(function: &MirFunction, target: BasicBlockId) -> bool {
    let cfg = Cfg::new(function);
    let mut worklist = cfg.successors(target).to_vec();
    let mut seen = HashSet::new();
    while let Some(block) = worklist.pop() {
        if block == target {
            return true;
        }
        if seen.insert(block) {
            worklist.extend_from_slice(cfg.successors(block));
        }
    }
    false
}

fn first_post_guard_block(
    function: &MirFunction,
    start: BasicBlockId,
    start_skip: usize,
    zero_locals: &HashSet<LocalId>,
) -> Result<Option<BasicBlockId>, CompileError> {
    let mut current = start;
    let mut seen = HashSet::new();
    while seen.insert(current.raw()) {
        let Some(block) = function.blocks.get(current) else {
            return Ok(None);
        };
        let statements = if current == start {
            &block.statements[start_skip..]
        } else {
            &block.statements
        };
        if !guard_statements_are_safe(statements, zero_locals) {
            return Ok(Some(current));
        }
        match &block.terminator {
            Terminator::Goto(target) if statements.is_empty() => {
                current = *target;
            }
            Terminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => {
                if operand_uses_any(discr, zero_locals) {
                    return Ok(Some(current));
                }
                let false_returns =
                    is_unobserving_return_block(function, *false_target, zero_locals);
                let true_returns = is_unobserving_return_block(function, *true_target, zero_locals);
                match (false_returns, true_returns) {
                    (true, false) => current = *true_target,
                    (false, true) => current = *false_target,
                    _ => return Ok(Some(current)),
                }
            }
            Terminator::Goto(_)
            | Terminator::SwitchInt { .. }
            | Terminator::Call { .. }
            | Terminator::Return(_)
            | Terminator::Unreachable => return Ok(Some(current)),
        }
    }
    Ok(None)
}

fn zero_init_local(statement: &Statement) -> Option<LocalId> {
    let Statement::ZeroInit {
        place: Place::Local(local),
        ..
    } = statement
    else {
        return None;
    };
    Some(*local)
}

fn guard_statements_are_safe(statements: &[Statement], zero_locals: &HashSet<LocalId>) -> bool {
    statements.iter().all(|statement| match statement {
        Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } => !zero_locals.contains(local) && !rvalue_uses_any(rvalue, zero_locals),
        Statement::Assign { .. }
        | Statement::Store { .. }
        | Statement::StorePointer { .. }
        | Statement::ZeroInit { .. } => false,
    })
}

fn is_unobserving_return_block(
    function: &MirFunction,
    block_id: BasicBlockId,
    zero_locals: &HashSet<LocalId>,
) -> bool {
    function.blocks.get(block_id).is_some_and(|block| {
        block.statements.is_empty()
            && matches!(
                &block.terminator,
                Terminator::Return(value)
                    if value
                        .as_ref()
                        .is_none_or(|value| !operand_uses_any(value, zero_locals))
            )
    })
}

fn rvalue_uses_any(rvalue: &Rvalue, locals: &HashSet<LocalId>) -> bool {
    let mut found = false;
    visit_rvalue_locals(rvalue, &mut |local| found |= locals.contains(&local));
    found
}

fn operand_uses_any(operand: &Operand, locals: &HashSet<LocalId>) -> bool {
    let mut found = false;
    visit_operand_locals(operand, &mut |local| found |= locals.contains(&local));
    found
}
