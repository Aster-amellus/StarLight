use crate::collection::Arena;
use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::mir::core::cfg::{rewrite_targets, terminator_successors};
use crate::mir::core::expr::operand_evaluation_is_discardable;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{BasicBlock, BasicBlockId, MirFunction, MirProgram, Operand, Terminator};

pub struct SimplifyCfg;

impl MirPass for SimplifyCfg {
    fn info(&self) -> PassInfo {
        PassInfo::new("simplify-cfg")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut changed_functions = 0usize;
        for function in &mut program.functions {
            if simplify_function(function)? {
                changed_functions += 1;
            }
        }
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        Ok(ChangeSet::cfg().preserved_if(changed_functions != 0))
    }
}

fn simplify_function(function: &mut MirFunction) -> Result<bool, CompileError> {
    let mut any_changed = false;
    loop {
        let mut changed = false;
        changed |= fold_simple_branches(function)?;
        changed |= thread_empty_goto_targets(function)?;
        changed |= merge_linear_blocks(function)?;
        changed |= remove_unreachable_blocks(function)?;

        if !changed {
            break;
        }
        any_changed = true;
    }

    Ok(any_changed)
}

fn fold_simple_branches(function: &mut MirFunction) -> Result<bool, CompileError> {
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        if let Some(terminator) = simplify_terminator(&block.terminator) {
            block.terminator = terminator;
            changed = true;
        }
    }
    Ok(changed)
}

fn simplify_terminator(terminator: &Terminator) -> Option<Terminator> {
    match terminator {
        Terminator::SwitchBool {
            discr: Operand::Const(value),
            false_target,
            true_target,
        } => {
            let target = if value.is_true() {
                *true_target
            } else {
                *false_target
            };
            Some(Terminator::Goto(target))
        }
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } if false_target == true_target && operand_evaluation_is_discardable(discr) => {
            Some(Terminator::Goto(*false_target))
        }
        Terminator::SwitchInt {
            discr: Operand::Const(ConstValue::I32(value)),
            cases,
            default_target,
        } => {
            let target = cases
                .iter()
                .find(|case| case.value == *value)
                .map(|case| case.target)
                .unwrap_or(*default_target);
            Some(Terminator::Goto(target))
        }
        Terminator::SwitchInt {
            discr,
            cases,
            default_target,
        } if cases.is_empty() && operand_evaluation_is_discardable(discr) => {
            Some(Terminator::Goto(*default_target))
        }
        Terminator::Goto(_)
        | Terminator::Call { .. }
        | Terminator::Return(_)
        | Terminator::Unreachable
        | Terminator::SwitchInt { .. }
        | Terminator::SwitchBool { .. } => None,
    }
}

fn thread_empty_goto_targets(function: &mut MirFunction) -> Result<bool, CompileError> {
    let mut changed = false;
    let mut cache = vec![None; function.blocks.len()];
    let entry = resolve_empty_goto_target_cached(function, function.entry, &mut cache)?;
    if entry != function.entry {
        function.entry = entry;
        changed = true;
    }

    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let mut terminator = block(function, block_id)?.terminator.clone();
        rewrite_targets(&mut terminator, |target| {
            resolve_empty_goto_target_cached(function, target, &mut cache)
        })?;
        let block = block_mut(function, block_id)?;
        if block.terminator != terminator {
            block.terminator = terminator;
            changed = true;
        }
    }
    Ok(changed)
}

fn merge_linear_blocks(function: &mut MirFunction) -> Result<bool, CompileError> {
    let pred_count = compute_predecessor_counts(function)?;
    let mut merged = vec![false; function.blocks.len()];
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut changed = false;

    for block_id in block_ids {
        let index = block_index(function, block_id)?;
        if merged[index] {
            continue;
        }

        while let Some(target) = goto_target(function, block_id)? {
            if target == block_id || target == function.entry {
                break;
            }

            let target_index = block_index(function, target)?;
            if merged[target_index] || pred_count[target_index] != 1 {
                break;
            }

            let target_block = block(function, target)?.clone();
            let current = block_mut(function, block_id)?;
            current.statements.extend(target_block.statements);
            current.terminator = target_block.terminator;
            merged[target_index] = true;
            changed = true;
        }
    }

    Ok(changed)
}

fn goto_target(
    function: &MirFunction,
    block_id: BasicBlockId,
) -> Result<Option<BasicBlockId>, CompileError> {
    Ok(match block(function, block_id)?.terminator {
        Terminator::Goto(target) => Some(target),
        Terminator::SwitchBool { .. }
        | Terminator::SwitchInt { .. }
        | Terminator::Call { .. }
        | Terminator::Return(_)
        | Terminator::Unreachable => None,
    })
}

fn remove_unreachable_blocks(function: &mut MirFunction) -> Result<bool, CompileError> {
    let old_entry = function.entry;
    let old_len = function.blocks.len();
    let reachable = reachable_blocks(function)?;
    let mut old_to_new = vec![None; function.blocks.len()];
    let mut blocks = Arena::new();
    let mut remapped = false;

    for old_id in reachable {
        let new_id = blocks.push(block(function, old_id)?.clone());
        if old_id != new_id {
            remapped = true;
        }
        old_to_new[block_index(function, old_id)?] = Some(new_id);
    }

    for (_, block) in blocks.iter_mut() {
        rewrite_targets_with_map(&mut block.terminator, &old_to_new)?;
    }

    let entry = remap_target(function.entry, &old_to_new)?;
    function.blocks = blocks;
    function.entry = entry;
    Ok(old_len != function.blocks.len() || old_entry != entry || remapped)
}

fn reachable_blocks(function: &MirFunction) -> Result<Vec<BasicBlockId>, CompileError> {
    let mut seen = vec![false; function.blocks.len()];
    let mut worklist = vec![function.entry];
    let mut reachable = Vec::new();
    let mut cursor = 0;

    while cursor < worklist.len() {
        let block_id = worklist[cursor];
        cursor += 1;

        let index = block_index(function, block_id)?;
        if seen[index] {
            continue;
        }
        seen[index] = true;
        reachable.push(block_id);
        worklist.extend(terminator_successors(
            &block(function, block_id)?.terminator,
        ));
    }

    Ok(reachable)
}

fn compute_predecessor_counts(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut pred_count = vec![0; function.blocks.len()];
    for (_, block) in function.blocks.iter() {
        for target in terminator_successors(&block.terminator) {
            pred_count[block_index(function, target)?] += 1;
        }
    }
    Ok(pred_count)
}

fn rewrite_targets_with_map(
    terminator: &mut Terminator,
    old_to_new: &[Option<BasicBlockId>],
) -> Result<(), CompileError> {
    match terminator {
        Terminator::Goto(target) => *target = remap_target(*target, old_to_new)?,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            *false_target = remap_target(*false_target, old_to_new)?;
            *true_target = remap_target(*true_target, old_to_new)?;
        }
        Terminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            *default_target = remap_target(*default_target, old_to_new)?;
            for case in cases {
                case.target = remap_target(case.target, old_to_new)?;
            }
        }
        Terminator::Call { target, .. } => *target = remap_target(*target, old_to_new)?,
        Terminator::Return(_) | Terminator::Unreachable => {}
    }
    Ok(())
}

fn resolve_empty_goto_target_cached(
    function: &MirFunction,
    target: BasicBlockId,
    cache: &mut [Option<BasicBlockId>],
) -> Result<BasicBlockId, CompileError> {
    let mut current = target;
    let mut path = Vec::new();
    let mut seen = vec![false; function.blocks.len()];

    loop {
        let index = block_index(function, current)?;
        if let Some(resolved) = cache[index] {
            cache_empty_goto_path(function, &path, resolved, cache)?;
            return Ok(resolved);
        }

        if seen[index] {
            cache_empty_goto_path(function, &path, current, cache)?;
            return Ok(current);
        }
        seen[index] = true;
        path.push(current);

        let block = block(function, current)?;
        if !block.statements.is_empty() {
            cache_empty_goto_path(function, &path, current, cache)?;
            return Ok(current);
        }

        match block.terminator {
            Terminator::Goto(next) if next != current => current = next,
            Terminator::Goto(_)
            | Terminator::SwitchBool { .. }
            | Terminator::SwitchInt { .. }
            | Terminator::Call { .. }
            | Terminator::Return(_)
            | Terminator::Unreachable => {
                cache_empty_goto_path(function, &path, current, cache)?;
                return Ok(current);
            }
        }
    }
}

fn cache_empty_goto_path(
    function: &MirFunction,
    path: &[BasicBlockId],
    resolved: BasicBlockId,
    cache: &mut [Option<BasicBlockId>],
) -> Result<(), CompileError> {
    for block_id in path {
        cache[block_index(function, *block_id)?] = Some(resolved);
    }
    Ok(())
}

fn remap_target(
    old: BasicBlockId,
    old_to_new: &[Option<BasicBlockId>],
) -> Result<BasicBlockId, CompileError> {
    old_to_new
        .get(old.raw() as usize)
        .copied()
        .flatten()
        .ok_or_else(|| {
            CompileError::new(format!(
                "internal error: MIR target bb{} was removed while still referenced",
                old.raw()
            ))
        })
}

fn block(function: &MirFunction, block_id: BasicBlockId) -> Result<&BasicBlock, CompileError> {
    block_index(function, block_id)?;
    function.blocks.get(block_id).ok_or_else(|| {
        CompileError::new(format!(
            "internal error: MIR block bb{} is missing",
            block_id.raw()
        ))
    })
}

fn block_mut(
    function: &mut MirFunction,
    block_id: BasicBlockId,
) -> Result<&mut BasicBlock, CompileError> {
    block_index(function, block_id)?;
    function.blocks.get_mut(block_id).ok_or_else(|| {
        CompileError::new(format!(
            "internal error: MIR block bb{} is missing",
            block_id.raw()
        ))
    })
}

fn block_index(function: &MirFunction, block_id: BasicBlockId) -> Result<usize, CompileError> {
    let index = block_id.raw() as usize;
    if index < function.blocks.len() {
        Ok(index)
    } else {
        Err(CompileError::new(format!(
            "internal error: MIR block target bb{} is out of range",
            block_id.raw()
        )))
    }
}
