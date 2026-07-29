use crate::error::CompileError;
use crate::mir::{BasicBlock, BasicBlockId, MirFunction, Terminator};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeSlot {
    Goto,
    CallNormal,
    SwitchFalse,
    SwitchTrue,
    SwitchIntDefault,
    SwitchIntCase(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EdgeRef {
    pub from: BasicBlockId,
    pub to: BasicBlockId,
    pub slot: EdgeSlot,
}

// Successor lists preserve CFG edge slots. A switch with both arms targeting the
// same block has two edges, which matters for predecessor counts and future phi
// placement; use `unique_terminator_successors` only for graph reachability.
pub fn terminator_successors(terminator: &Terminator) -> Vec<BasicBlockId> {
    match terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => vec![*target],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![*false_target, *true_target],
        Terminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            let mut out = Vec::with_capacity(cases.len() + 1);
            out.push(*default_target);
            out.extend(cases.iter().map(|case| case.target));
            out
        }
        Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

pub fn unique_terminator_successors(terminator: &Terminator) -> Vec<BasicBlockId> {
    let mut out = Vec::new();
    for target in terminator_successors(terminator) {
        if !out.contains(&target) {
            out.push(target);
        }
    }
    out
}

pub fn block_successors(block: &BasicBlock) -> Vec<BasicBlockId> {
    terminator_successors(&block.terminator)
}

pub fn unique_block_successors(block: &BasicBlock) -> Vec<BasicBlockId> {
    unique_terminator_successors(&block.terminator)
}

pub fn forward_successors(block: &BasicBlock) -> Vec<BasicBlockId> {
    match &block.terminator {
        Terminator::Goto(target) => vec![*target],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![*false_target, *true_target],
        Terminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            let mut out = Vec::with_capacity(cases.len() + 1);
            out.push(*default_target);
            out.extend(cases.iter().map(|case| case.target));
            out
        }
        Terminator::Call { .. } | Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

pub fn terminator_edges(from: BasicBlockId, terminator: &Terminator) -> Vec<EdgeRef> {
    match terminator {
        Terminator::Goto(target) => vec![EdgeRef {
            from,
            to: *target,
            slot: EdgeSlot::Goto,
        }],
        Terminator::Call { target, .. } => vec![EdgeRef {
            from,
            to: *target,
            slot: EdgeSlot::CallNormal,
        }],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![
            EdgeRef {
                from,
                to: *false_target,
                slot: EdgeSlot::SwitchFalse,
            },
            EdgeRef {
                from,
                to: *true_target,
                slot: EdgeSlot::SwitchTrue,
            },
        ],
        Terminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            let mut out = Vec::with_capacity(cases.len() + 1);
            out.push(EdgeRef {
                from,
                to: *default_target,
                slot: EdgeSlot::SwitchIntDefault,
            });
            out.extend(cases.iter().enumerate().map(|(index, case)| EdgeRef {
                from,
                to: case.target,
                slot: EdgeSlot::SwitchIntCase(index),
            }));
            out
        }
        Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

pub fn replace_all_targets(
    terminator: &mut Terminator,
    old: BasicBlockId,
    new: BasicBlockId,
) -> usize {
    let mut replaced = 0;
    let _ = rewrite_targets(terminator, |target| {
        if target == old {
            replaced += 1;
            Ok(new)
        } else {
            Ok(target)
        }
    });
    replaced
}

pub fn replace_edge_slot(terminator: &mut Terminator, slot: EdgeSlot, new: BasicBlockId) -> bool {
    match (terminator, slot) {
        (Terminator::Goto(target), EdgeSlot::Goto)
        | (Terminator::Call { target, .. }, EdgeSlot::CallNormal) => {
            *target = new;
            true
        }
        (Terminator::SwitchBool { false_target, .. }, EdgeSlot::SwitchFalse) => {
            *false_target = new;
            true
        }
        (Terminator::SwitchBool { true_target, .. }, EdgeSlot::SwitchTrue) => {
            *true_target = new;
            true
        }
        (Terminator::SwitchInt { default_target, .. }, EdgeSlot::SwitchIntDefault) => {
            *default_target = new;
            true
        }
        (Terminator::SwitchInt { cases, .. }, EdgeSlot::SwitchIntCase(index)) => {
            if let Some(case) = cases.get_mut(index) {
                case.target = new;
                true
            } else {
                false
            }
        }
        _ => false,
    }
}

pub fn rewrite_targets(
    terminator: &mut Terminator,
    mut rewrite: impl FnMut(BasicBlockId) -> Result<BasicBlockId, CompileError>,
) -> Result<(), CompileError> {
    match terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => *target = rewrite(*target)?,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            *false_target = rewrite(*false_target)?;
            *true_target = rewrite(*true_target)?;
        }
        Terminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            *default_target = rewrite(*default_target)?;
            for case in cases {
                case.target = rewrite(case.target)?;
            }
        }
        Terminator::Return(_) | Terminator::Unreachable => {}
    }
    Ok(())
}

pub fn predecessor_counts(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut counts = vec![0; function.blocks.len()];
    for (_, block) in function.blocks.iter() {
        for target in block_successors(block) {
            counts[block_index(function, target)?] += 1;
        }
    }
    Ok(counts)
}

pub fn unique_predecessor_counts(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut counts = vec![0; function.blocks.len()];
    for (_, block) in function.blocks.iter() {
        for target in unique_block_successors(block) {
            counts[block_index(function, target)?] += 1;
        }
    }
    Ok(counts)
}

pub fn reachable_blocks(function: &MirFunction) -> Result<Vec<BasicBlockId>, CompileError> {
    let mut seen = vec![false; function.blocks.len()];
    let mut worklist = vec![function.entry];
    let mut reachable = Vec::new();
    let mut cursor = 0usize;

    while cursor < worklist.len() {
        let block_id = worklist[cursor];
        cursor += 1;

        let index = block_index(function, block_id)?;
        if seen[index] {
            continue;
        }
        seen[index] = true;
        reachable.push(block_id);

        let Some(block) = function.blocks.get(block_id) else {
            return Err(CompileError::new("internal error: missing MIR block"));
        };
        worklist.extend(block_successors(block));
    }

    Ok(reachable)
}

pub fn block_index(function: &MirFunction, block_id: BasicBlockId) -> Result<usize, CompileError> {
    let index = block_id.raw() as usize;
    if index < function.blocks.len() {
        Ok(index)
    } else {
        Err(CompileError::new(format!(
            "internal error: MIR block bb{} is out of range",
            block_id.raw()
        )))
    }
}
