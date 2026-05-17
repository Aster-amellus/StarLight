use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub struct LoadStoreForward;

#[derive(Debug, Clone)]
struct CachedValue {
    value: Operand,
    uses: Vec<LocalId>,
}

impl MirPass for LoadStoreForward {
    fn name(&self) -> &'static str {
        "load-store-forward"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            forward_function(function)?;
        }
        Ok(())
    }
}

fn forward_function(function: &mut MirFunction) -> Result<(), CompileError> {
    let alias = AliasFacts::new(function);
    let pred_count = predecessor_counts(function)?;
    let mut incoming = vec![None; function.blocks.len()];
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let index = block_index(function, block_id)?;
        let mut memory = incoming[index].take().unwrap_or_default();
        let targets = {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return Err(CompileError::new("internal error: missing MIR block"));
            };
            forward_block(block, &mut memory, &alias);
            forward_successors(block)
        };
        for target in targets {
            let target_index = block_index(function, target)?;
            if pred_count[target_index] == 1 && target.raw() > block_id.raw() {
                incoming[target_index] = Some(memory.clone());
            }
        }
    }
    Ok(())
}

fn forward_block(
    block: &mut BasicBlock,
    memory: &mut BTreeMap<MemoryKey, CachedValue>,
    alias: &AliasFacts,
) {
    for statement in &mut block.statements {
        match statement {
            Statement::Assign { place, rvalue } => {
                rewrite_place_operands(place, memory, alias);
                rewrite_rvalue_operands(rvalue, memory, alias);
                match place {
                    Place::Local(local) => {
                        kill_local(*local, memory);
                        record_local_load(*local, rvalue, memory, alias);
                    }
                    Place::Global(_) | Place::Deref(_) | Place::Index { .. } => {
                        kill_may_alias_place(place, memory, alias);
                        record_memory_write(place, rvalue, memory, alias);
                    }
                }
            }
            Statement::Store { address, value, .. } => {
                rewrite_operand(address, memory, alias);
                rewrite_operand(value, memory, alias);
                kill_may_alias_address(address, memory, alias);
            }
            Statement::ZeroInit { place, .. } => {
                rewrite_place_operands(place, memory, alias);
                kill_may_alias_place(place, memory, alias);
            }
        }
    }
    rewrite_terminator(&mut block.terminator, memory, alias);
}

fn record_local_load(
    local: LocalId,
    rvalue: &Rvalue,
    memory: &mut BTreeMap<MemoryKey, CachedValue>,
    alias: &AliasFacts,
) {
    match rvalue {
        Rvalue::Use(Operand::Copy(place)) => {
            if let Some(key) = load_cache_key(place, alias) {
                memory.insert(key, cached_copy_local(local));
            }
        }
        Rvalue::Load(place) => {
            if let Some(key) = load_cache_key(place, alias) {
                memory.insert(key, cached_copy_local(local));
            }
        }
        Rvalue::Use(_) | Rvalue::Unary { .. } | Rvalue::Binary { .. } | Rvalue::Cast { .. } => {}
        Rvalue::AddressOf(_) => {}
    }
}

fn record_memory_write(
    place: &Place,
    rvalue: &Rvalue,
    memory: &mut BTreeMap<MemoryKey, CachedValue>,
    alias: &AliasFacts,
) {
    let Some(key) = load_cache_key(place, alias) else {
        return;
    };
    let Rvalue::Use(value) = rvalue else {
        return;
    };
    if is_cacheable_value(value) {
        memory.insert(
            key,
            CachedValue {
                value: value.clone(),
                uses: local_uses_in_place(place)
                    .into_iter()
                    .chain(local_uses_in_operand(value))
                    .collect(),
            },
        );
    }
}

fn rewrite_terminator(
    terminator: &mut Terminator,
    memory: &mut BTreeMap<MemoryKey, CachedValue>,
    alias: &AliasFacts,
) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::SwitchBool { discr, .. } => rewrite_operand(discr, memory, alias),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, memory, alias);
            }
            if let Some(destination) = destination {
                rewrite_place_operands(destination, memory, alias);
            }
            memory.clear();
        }
        Terminator::Return(Some(value)) => rewrite_operand(value, memory, alias),
        Terminator::Return(None) => {}
    }
}

fn predecessor_counts(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut pred_count = vec![0; function.blocks.len()];
    for (_, block) in function.blocks.iter() {
        for target in successors(block) {
            pred_count[block_index(function, target)?] += 1;
        }
    }
    Ok(pred_count)
}

fn successors(block: &BasicBlock) -> Vec<BasicBlockId> {
    match &block.terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => vec![*target],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![*false_target, *true_target],
        Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

fn forward_successors(block: &BasicBlock) -> Vec<BasicBlockId> {
    match &block.terminator {
        Terminator::Goto(target) => vec![*target],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![*false_target, *true_target],
        Terminator::Call { .. } | Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

fn block_index(function: &MirFunction, block_id: BasicBlockId) -> Result<usize, CompileError> {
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

fn rewrite_rvalue_operands(
    rvalue: &mut Rvalue,
    memory: &BTreeMap<MemoryKey, CachedValue>,
    alias: &AliasFacts,
) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, memory, alias),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => rewrite_operand(arg, memory, alias),
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, memory, alias);
            rewrite_operand(rhs, memory, alias);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            rewrite_place_operands(place, memory, alias)
        }
    }
}

fn rewrite_operand(
    operand: &mut Operand,
    memory: &BTreeMap<MemoryKey, CachedValue>,
    alias: &AliasFacts,
) {
    match operand {
        Operand::Const(_) | Operand::Move(_) => {}
        Operand::Copy(place) => {
            if let Some(key) = load_cache_key(place, alias) {
                if let Some(cached) = memory.get(&key) {
                    *operand = cached.value.clone();
                    return;
                }
            }
            rewrite_place_operands(place, memory, alias);
        }
    }
}

fn rewrite_place_operands(
    place: &mut Place,
    memory: &BTreeMap<MemoryKey, CachedValue>,
    alias: &AliasFacts,
) {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, index, .. } => {
            rewrite_place_operands(base, memory, alias);
            rewrite_operand(index, memory, alias);
        }
    }
}

fn kill_local(local: LocalId, memory: &mut BTreeMap<MemoryKey, CachedValue>) {
    memory.retain(|_, cached| {
        !cached.uses.contains(&local) && !operand_mentions_local(&cached.value, local)
    });
}

fn cached_copy_local(local: LocalId) -> CachedValue {
    CachedValue {
        value: Operand::Copy(Box::new(Place::Local(local))),
        uses: vec![local],
    }
}

fn load_cache_key(place: &Place, alias: &AliasFacts) -> Option<MemoryKey> {
    alias
        .precise_place_key(place)
        .or_else(|| alias.exact_place_key(place))
}

fn kill_may_alias_place(
    place: &Place,
    memory: &mut BTreeMap<MemoryKey, CachedValue>,
    alias: &AliasFacts,
) {
    memory.retain(|key, _| !alias.key_may_alias_place(key, place));
}

fn kill_may_alias_address(
    address: &Operand,
    memory: &mut BTreeMap<MemoryKey, CachedValue>,
    alias: &AliasFacts,
) {
    memory.retain(|key, _| !alias.key_may_alias_address(key, address));
}

fn is_cacheable_value(value: &Operand) -> bool {
    matches!(value, Operand::Const(_) | Operand::Copy(_))
}

fn operand_mentions_local(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Const(_) => false,
        Operand::Copy(place) | Operand::Move(place) => place_mentions_local(place, local),
    }
}

fn place_mentions_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(candidate) | Place::Deref(candidate) => *candidate == local,
        Place::Global(_) => false,
        Place::Index { base, index, .. } => {
            place_mentions_local(base, local) || operand_mentions_local(index, local)
        }
    }
}

fn local_uses_in_operand(operand: &Operand) -> Vec<LocalId> {
    let mut out = Vec::new();
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => collect_place_uses(place, &mut out),
    }
    out
}

fn local_uses_in_place(place: &Place) -> Vec<LocalId> {
    let mut out = Vec::new();
    collect_place_uses(place, &mut out);
    out
}

fn collect_place_uses(place: &Place, out: &mut Vec<LocalId>) {
    match place {
        Place::Local(local) | Place::Deref(local) => out.push(*local),
        Place::Global(_) => {}
        Place::Index { base, index, .. } => {
            collect_place_uses(base, out);
            match index {
                Operand::Const(_) => {}
                Operand::Copy(place) | Operand::Move(place) => collect_place_uses(place, out),
            }
        }
    }
}
