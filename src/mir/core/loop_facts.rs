use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::mir::analysis::{LoopInfo, NaturalLoop};
use crate::mir::{
    BasicBlockId, LocalId, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
};

pub fn loop_defined_locals(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<HashSet<LocalId>, CompileError> {
    Ok(loop_local_def_counts(function, loop_blocks)?
        .into_keys()
        .collect())
}

pub fn loop_local_def_counts(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<HashMap<LocalId, usize>, CompileError> {
    let mut counts = HashMap::new();
    for block_id in loop_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid MIR loop block"))?;
        for statement in &block.statements {
            match statement {
                Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => {
                    count_place_definition(place, &mut counts);
                }
                Statement::Store { .. } => {}
            }
        }
        if let Terminator::Call {
            destination: Some(destination),
            ..
        } = &block.terminator
        {
            count_place_definition(destination, &mut counts);
        }
    }
    Ok(counts)
}

pub fn loop_assigned_local_counts(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<HashMap<LocalId, usize>, CompileError> {
    let mut counts = HashMap::new();
    for block_id in loop_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("invalid loop block"))?;
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            {
                *counts.entry(*local).or_insert(0) += 1;
            }
        }
    }
    Ok(counts)
}

pub fn loop_contains_call(function: &MirFunction, loop_blocks: &HashSet<BasicBlockId>) -> bool {
    loop_blocks.iter().any(|block_id| {
        function
            .blocks
            .get(*block_id)
            .is_some_and(|block| matches!(block.terminator, Terminator::Call { .. }))
    })
}

pub fn loop_touches_memory(function: &MirFunction, loop_blocks: &HashSet<BasicBlockId>) -> bool {
    loop_blocks.iter().any(|block_id| {
        function.blocks.get(*block_id).is_some_and(|block| {
            block.statements.iter().any(statement_touches_memory)
                || terminator_touches_memory(&block.terminator)
        })
    })
}

pub fn is_innermost_loop(loops: &LoopInfo, natural_loop: &NaturalLoop) -> bool {
    let blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    !loops.loops.iter().any(|candidate| {
        candidate.header != natural_loop.header
            && blocks.contains(&candidate.header)
            && candidate.blocks.iter().all(|block| blocks.contains(block))
    })
}

pub fn count_place_definition(place: &Place, counts: &mut HashMap<LocalId, usize>) {
    match place {
        Place::Local(local) => {
            *counts.entry(*local).or_insert(0) += 1;
        }
        Place::Index { base, .. } => count_place_definition(base, counts),
        Place::Global(_) | Place::Deref(_) => {}
    }
}

fn statement_touches_memory(statement: &Statement) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            place_value_touches_memory(place) || rvalue_touches_memory(rvalue)
        }
        Statement::Store { .. } | Statement::ZeroInit { .. } => true,
    }
}

fn terminator_touches_memory(terminator: &Terminator) -> bool {
    match terminator {
        Terminator::SwitchBool { discr, .. } => operand_touches_memory(discr),
        Terminator::SwitchInt { discr, .. } => operand_touches_memory(discr),
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter().any(operand_touches_memory)
                || destination.as_ref().is_some_and(place_value_touches_memory)
        }
        Terminator::Return(Some(value)) => operand_touches_memory(value),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => false,
    }
}

fn rvalue_touches_memory(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_touches_memory(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_touches_memory(arg),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_touches_memory(lhs) || operand_touches_memory(rhs)
        }
        Rvalue::AddressOf(place) => place_address_touches_memory(place),
        Rvalue::Load(_) => true,
    }
}

fn operand_touches_memory(operand: &Operand) -> bool {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => {
            place_value_touches_memory(place) || place_address_touches_memory(place)
        }
        Operand::Const(_) => false,
    }
}

fn place_value_touches_memory(place: &Place) -> bool {
    match place {
        Place::Local(_) => false,
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => true,
    }
}

fn place_address_touches_memory(place: &Place) -> bool {
    match place {
        Place::Index { base, index, .. } => {
            place_address_touches_memory(base) || operand_touches_memory(index)
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => false,
    }
}
