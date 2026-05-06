use crate::collection::Arena;
use crate::error::CompileError;
use crate::mir::passes::MirPass;
use crate::mir::{BasicBlock, BasicBlockId, MirFunction, MirProgram, Operand, Terminator};

pub struct SimplifyCfg;

impl MirPass for SimplifyCfg {
    fn name(&self) -> &'static str {
        "simplify-cfg"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            simplify_function(function)?;
        }
        Ok(())
    }
}

fn simplify_function(function: &mut MirFunction) -> Result<(), CompileError> {
    fold_simple_branches(function)?;
    thread_empty_goto_targets(function)?;
    remove_unreachable_blocks(function)
}

fn fold_simple_branches(function: &mut MirFunction) -> Result<(), CompileError> {
    for raw in 0..function.blocks.len() {
        let block_id = BasicBlockId::from_raw(raw as u32);
        let block = block_mut(function, block_id)?;
        if let Some(terminator) = simplify_terminator(&block.terminator) {
            block.terminator = terminator;
        }
    }
    Ok(())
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
            false_target,
            true_target,
            ..
        } if false_target == true_target => Some(Terminator::Goto(*false_target)),
        Terminator::Goto(_)
        | Terminator::Call { .. }
        | Terminator::Return(_)
        | Terminator::Unreachable
        | Terminator::SwitchBool { .. } => None,
    }
}

fn thread_empty_goto_targets(function: &mut MirFunction) -> Result<(), CompileError> {
    function.entry = resolve_empty_goto_target(function, function.entry)?;

    for raw in 0..function.blocks.len() {
        let block_id = BasicBlockId::from_raw(raw as u32);
        let mut terminator = block(function, block_id)?.terminator.clone();
        rewrite_targets(function, &mut terminator, resolve_empty_goto_target)?;
        block_mut(function, block_id)?.terminator = terminator;
    }
    Ok(())
}

fn remove_unreachable_blocks(function: &mut MirFunction) -> Result<(), CompileError> {
    let reachable = reachable_blocks(function)?;
    let mut old_to_new = vec![None; function.blocks.len()];
    let mut blocks = Arena::new();

    for old_id in reachable {
        let new_id = blocks.push(block(function, old_id)?.clone());
        old_to_new[block_index(function, old_id)?] = Some(new_id);
    }

    for raw in 0..blocks.len() {
        let block_id = BasicBlockId::from_raw(raw as u32);
        let block = blocks.get_mut(block_id).ok_or_else(|| {
            CompileError::new(format!(
                "internal error: rebuilt MIR block bb{} is missing",
                block_id.raw()
            ))
        })?;
        rewrite_targets_with_map(&mut block.terminator, &old_to_new)?;
    }

    let entry = remap_target(function.entry, &old_to_new)?;
    function.blocks = blocks;
    function.entry = entry;
    Ok(())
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
        push_successors(&block(function, block_id)?.terminator, &mut worklist);
    }

    Ok(reachable)
}

fn rewrite_targets(
    function: &MirFunction,
    terminator: &mut Terminator,
    mut rewrite: impl FnMut(&MirFunction, BasicBlockId) -> Result<BasicBlockId, CompileError>,
) -> Result<(), CompileError> {
    match terminator {
        Terminator::Goto(target) => *target = rewrite(function, *target)?,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            *false_target = rewrite(function, *false_target)?;
            *true_target = rewrite(function, *true_target)?;
        }
        Terminator::Call { target, .. } => *target = rewrite(function, *target)?,
        Terminator::Return(_) | Terminator::Unreachable => {}
    }
    Ok(())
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
        Terminator::Call { target, .. } => *target = remap_target(*target, old_to_new)?,
        Terminator::Return(_) | Terminator::Unreachable => {}
    }
    Ok(())
}

fn push_successors(terminator: &Terminator, out: &mut Vec<BasicBlockId>) {
    match terminator {
        Terminator::Goto(target) => out.push(*target),
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            out.push(*false_target);
            out.push(*true_target);
        }
        Terminator::Call { target, .. } => out.push(*target),
        Terminator::Return(_) | Terminator::Unreachable => {}
    }
}

fn resolve_empty_goto_target(
    function: &MirFunction,
    target: BasicBlockId,
) -> Result<BasicBlockId, CompileError> {
    let mut current = target;
    let mut seen = vec![false; function.blocks.len()];

    loop {
        let index = block_index(function, current)?;
        if seen[index] {
            return Ok(current);
        }
        seen[index] = true;

        let block = block(function, current)?;
        if !block.statements.is_empty() {
            return Ok(current);
        }

        match block.terminator {
            Terminator::Goto(next) if next != current => current = next,
            Terminator::Goto(_)
            | Terminator::SwitchBool { .. }
            | Terminator::Call { .. }
            | Terminator::Return(_)
            | Terminator::Unreachable => return Ok(current),
        }
    }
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
